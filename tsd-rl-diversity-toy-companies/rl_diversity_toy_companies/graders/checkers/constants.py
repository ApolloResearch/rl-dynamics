import re

CODE_FENCE_MARKER = "```"
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
TRAILING_EOS_MARKER_RE = re.compile(r"(?:<\|im_end\|>|<\|endoftext\|>)+\s*$")
