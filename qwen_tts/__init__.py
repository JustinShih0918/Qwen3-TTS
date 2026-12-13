# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
qwen_tts: Qwen-TTS package.
"""
import os as _os

# ROCm: MIOpen's default find mode runs an exhaustive kernel search the first time it sees each new
# convolution shape. The speech decoder's shapes depend on the output length, which differs on every
# request, so every request paid 7-16 s on an RX 9070 (vs 0.1 s once tuned). FAST uses the find
# database when it has an entry and MIOpen's immediate-mode choice otherwise (0.2-0.4 s).
# No effect on CUDA. Set MIOPEN_FIND_MODE yourself to override.
_os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

from .inference.qwen3_tts_model import Qwen3TTSModel, VoiceClonePromptItem
from .inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

__all__ = ["__version__"]