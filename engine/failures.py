# SPDX-License-Identifier: AGPL-3.0-only
from enum import StrEnum


class Failure(StrEnum):
    INVALID_DATASET = "invalid_dataset"
    INVALID_ANNOTATIONS = "invalid_annotations"
    DATASET_LIMIT = "dataset_limit_exceeded"
    MISSING_COVERAGE = "missing_class_coverage"
    DUPLICATE_SPLIT = "duplicate_dataset_split_content"
    EVALUATION_LEAKAGE = "evaluation_leakage"
    RUNTIME_UNAVAILABLE = "runtime_unavailable"
    CUDA_UNAVAILABLE = "cuda_unavailable"
    CUDA_MEMORY = "cuda_out_of_memory"
    CPU_MEMORY = "cpu_memory_exhausted"
    STORAGE = "storage_quota_exceeded"
    CHECKPOINT_MISSING = "checkpoint_missing"
    CHECKPOINT_INTEGRITY = "checkpoint_integrity_failure"
    TRAINING = "training_failed"
    EVALUATION = "evaluation_failed"
    INFERENCE = "inference_failed"
    MEDIA = "media_decoding_failed"
    TIMEOUT = "job_timeout"
    INTERRUPTED = "interrupted_execution"
    INTERNAL = "execution_failed"


class JobError(ValueError):
    def __init__(self, code: Failure, message: str):
        super().__init__(message)
        self.code = code
