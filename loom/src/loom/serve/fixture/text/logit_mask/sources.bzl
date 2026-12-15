# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source closure for the logit-mask text serving fixture."""

LOGIT_MASK_SOURCE_FILES = [
    "advance.loom",
    "control.loom",
    "model.json",
    "prepare.loom",
    "storage.loom",
    "tokenizer.json",
    "weights.loom",
]

LOGIT_MASK_SOURCES = [
    "//loom/src/loom/serve/fixture/text/logit_mask:" + path
    for path in LOGIT_MASK_SOURCE_FILES
]
