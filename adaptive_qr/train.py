"""AQR weight fitting for fixed observation windows."""

import itertools
import random

import numpy as np
import torch

from .model import (
    AdaptiveQRNet,
    SplitCACVRollout,
    SplitCVCVRollout,
    grouped_state_loss,
    weighted_tracking_loss,
)


def shuffled(size, seed, batch_size):
    rng = random.Random(seed)
    order = list(range(size))
    while True:
        rng.shuffle(order)
        for start in range(0, size, batch_size):
            yield order[start : start + batch_size]


def objective(net, rollout, batch, loss_weights):
    gt, obs, mask, quality, *extra = batch
    if isinstance(rollout, SplitCACVRollout):
        result = rollout(net, obs, gt, mask, quality, base_q=extra[0], base_r=extra[1])
        loss = grouped_state_loss(result.target, result.posterior)[0]
    else:
        result = rollout(net, obs, gt, mask, quality, velocity=extra[0])
        loss = weighted_tracking_loss(
            result.target, result.posterior, result.prior, mask, **loss_weights
        )[0]
    penalty = result.q_deltas.square().mean() + result.r_deltas.square().mean()
    return loss, penalty


def fit(cfg, training, validation, path, limit, options):
    if limit is not None and limit < 1:
        raise ValueError("Training duration must be positive")
    size = options["batch_size"]
    random.seed(90)
    np.random.seed(90)
    torch.manual_seed(90)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = AdaptiveQRNet(cfg).to(device)
    cv = cfg.dt == 0.5
    rollout = (SplitCVCVRollout if cv else SplitCACVRollout)(cfg).to(device)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=8 if cv else 2
    )
    rng = random.Random(190)
    if cv:
        for length, batch in validation.items():
            ix = rng.sample(range(len(batch[0])), min(1024, len(batch[0])))
            validation[length] = tuple(x[ix] for x in batch)
        steps = max(500, 2 * max((len(batch[0]) + size - 1) // size for batch in training.values()))
        streams = {key: shuffled(len(batch[0]), 90 + key, size) for key, batch in training.items()}
        keys = itertools.cycle(training)
        period = 10
    else:
        steps, period = limit, 1
        generator = torch.Generator().manual_seed(90)
    path.parent.mkdir(exist_ok=True, parents=True)
    best = float("inf")
    best_step = 0

    def forward(batch, ids):
        return objective(
            net, rollout, [data[ids].to(device) for data in batch], options.get("loss_weights", {})
        )

    for step in range(1, (limit or steps) + 1):
        net.train()
        if cv:
            key = next(keys)
            batches = [(training[key], next(streams[key]))]
        else:
            order = torch.randperm(len(training[0]), generator=generator)
            batches = ((training, idx) for idx in order.split(size))
        for batch, ids in batches:
            optimizer.zero_grad(set_to_none=True)
            state, reg = forward(batch, ids)
            loss = state + options["regularization"] * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), options["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
        if step % period and step != (limit or steps):
            continue
        net.eval()
        with torch.no_grad():
            losses = []
            for batch in validation.values():
                total = 0.0
                for ids in torch.arange(len(batch[0])).split(size):
                    total += float(forward(batch, ids)[0]) * len(ids)
                losses.append(total / len(batch[0]))
        score = float(np.mean(losses))
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation loss")
        schedule.step(score)
        if score < best:
            best = score
            best_step = step
            tmp = path.with_suffix(".tmp")
            torch.save(net.state_dict(), tmp)
            tmp.replace(path)
        print(path.stem, step, score, flush=True)
        if cv and step >= max(120, steps - 1) and step - best_step >= 100:
            break
