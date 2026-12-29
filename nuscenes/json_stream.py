"""逐条解码 nuScenes 的大 JSON 表，内存只保留当前条目和读取缓冲区。"""

import json
import re
from typing import TextIO


class JsonStream:
    _CHUNK_SIZE = 1024 * 1024
    _MAX_VALUE_SIZE = 16 * 1024 * 1024
    _whitespace = re.compile(r"[ \t\r\n]*")

    def __init__(self, source: TextIO):
        self.source = source
        self.name = getattr(source, "name", "JSON stream")
        self.buffer = ""
        self.position = 0
        self.decoder = json.JSONDecoder()

    def _read(self) -> bool:
        chunk = self.source.read(self._CHUNK_SIZE)
        if not chunk:
            return False
        self.buffer = self.buffer[self.position :] + chunk
        self.position = 0
        return True

    def peek(self) -> str:
        while True:
            self.position = self._whitespace.match(self.buffer, self.position).end()
            if self.position < len(self.buffer):
                return self.buffer[self.position]
            if not self._read():
                return ""

    def take(self, expected: str) -> None:
        if self.peek() != expected:
            raise ValueError(f"{self.name}: JSON 中应为 {expected!r}")
        self.position += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.position)
            except json.JSONDecodeError as error:
                # 单条记录应远小于整张表。尽早报告损坏的输入，避免读入整个文件。
                if len(self.buffer) - self.position >= self._MAX_VALUE_SIZE or not self._read():
                    raise ValueError(f"{self.name}: 无法解码 JSON 条目") from error
                continue
            # 数字在读取边界处可能只解码了前几位。
            at_boundary = end == len(self.buffer)
            partial_number = (
                not at_boundary and type(value) in (int, float) and self.buffer[end] in ".eE"
            )
            if (at_boundary or partial_number) and self._read():
                continue
            self.position = end
            return value

    def array(self):
        self.take("[")
        if self.peek() != "]":
            while True:
                yield self.value()
                if self.peek() == "]":
                    break
                self.take(",")
        self.take("]")

    def object_keys(self):
        """调用方消费每个键的值，可以继续逐条读取嵌套对象。"""
        self.take("{")
        if self.peek() != "}":
            while True:
                if self.peek() != '"':
                    raise ValueError(f"{self.name}: JSON 对象键应为字符串")
                key = self.value()
                self.take(":")
                yield key
                if self.peek() == "}":
                    break
                self.take(",")
        self.take("}")
