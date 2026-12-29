import os
import numpy as np

from .geometry import read_calib, read_pose, read_oxts_pose


class KittiTrackingDataset:
    def __init__(self, root_path, seq_id, det_2d_reader=None, det_3d_reader=None):
        self.seq_name = str(seq_id).zfill(4)
        self.root_path = root_path
        self.velo_path = os.path.join(self.root_path, "velodyne", self.seq_name)
        self.image_path = os.path.join(self.root_path, "image_02", self.seq_name)
        self.calib_path = os.path.join(self.root_path, "calib", self.seq_name)
        self.pose_path = os.path.join(self.root_path, "pose", self.seq_name, "pose.txt")
        self.oxts_path = os.path.join(self.root_path, "oxts", self.seq_name + ".txt")

        # KITTI 帧号连续，遍历长度应等于实际图像数。旧实现无条件减一，导致每个
        # 序列最后一帧完全不进入 tracker；同时 os.listdir 可能混入非图像文件。
        self.all_ids = sorted(
            name for name in os.listdir(self.image_path) if name.lower().endswith(".png")
        )
        calib_path = self.calib_path + ".txt"

        self.P2, self.V2C = read_calib(calib_path)
        if os.path.isfile(self.pose_path):
            self.poses = read_pose(self.pose_path)
        elif os.path.isfile(self.oxts_path):
            # KITTI test 不随仓库本地数据提供派生 pose；直接从官方 OXTS
            # 确定性生成与 training pose 同约定的相对首帧 ego pose。
            self.poses = read_oxts_pose(self.oxts_path)
        else:
            raise FileNotFoundError(
                f"缺少 ego pose: {self.pose_path}；同时缺少 OXTS: {self.oxts_path}"
            )
        if len(self.poses) != len(self.all_ids):
            raise ValueError(
                f"seq{self.seq_name}: pose/图像帧数不一致 {len(self.poses)} != {len(self.all_ids)}"
            )

        self.det_2d_reader = det_2d_reader
        self.det_3d_reader = det_3d_reader
        self._seq_id = seq_id

    def read_det_2d(self, frame_id: int) -> np.ndarray:
        if self.det_2d_reader is None:
            return np.zeros((0, 5), dtype=np.float32)
        return self.det_2d_reader.read_frame(self._seq_id, frame_id)

    def __len__(self):
        return len(self.all_ids)

    def __getitem__(self, item):

        str(item).zfill(6)

        if item in self.poses.keys():
            pose = self.poses[item]
        else:
            pose = None

        if self.det_3d_reader is not None:
            # 统一 3D 检测读取器，输出标准格式 [h,w,l,x_velo,y_velo,z_bottom,ry_cam]
            objects, det_scores = self.det_3d_reader.read_frame(self._seq_id, item, self.V2C)
        else:
            objects = np.zeros(shape=(0, 7))
            det_scores = np.zeros(shape=(0,))

        return self.P2, self.V2C, None, None, objects, det_scores, pose
