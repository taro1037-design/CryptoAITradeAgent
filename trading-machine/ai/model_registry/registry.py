"""The model registry (Phase 11).

A model artifact is immutable and identified by its **provenance**, not its
filename. In particular, a model *is* its training window: ``training_end`` is part
of the identity, so "which model produced this prediction, and what could it have
seen?" is answerable months later (FreqAI's ``timestamp_model_id``).

Two hard rules:

* **Never deploy an unvalidated model.** ``promote`` refuses a candidate that has
  not passed validation, and refuses to move straight to DEPLOYED without a shadow
  period.
* **A model refuses to load against a mismatched feature schema.** Without that
  guard, a feature refactor silently produces a model consuming misaligned inputs —
  a failure that yields plausible numbers and no error.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum, unique
from pathlib import Path
from typing import Any, ClassVar

from core.domain.identifiers import ModelId
from core.domain.primitives import UnixNanos
from core.domain.trading import ModelVersion

__all__ = ["DeploymentStatus", "ModelRegistry", "RegistryEntry", "ValidationResult"]


@unique
class DeploymentStatus(StrEnum):
    CANDIDATE = "CANDIDATE"  # trained, not yet validated
    VALIDATED = "VALIDATED"  # passed the gauntlet, not yet live
    SHADOW = "SHADOW"  # predicting live, executing nothing
    DEPLOYED = "DEPLOYED"
    RETIRED = "RETIRED"

    @property
    def may_serve_predictions(self) -> bool:
        return self in (DeploymentStatus.SHADOW, DeploymentStatus.DEPLOYED)

    @property
    def may_influence_trading(self) -> bool:
        """Shadow models predict but never influence. That is the whole point."""
        return self is DeploymentStatus.DEPLOYED


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """The gauntlet's verdict. Every gate must pass."""

    bias_audit_passed: bool
    walk_forward_folds: int
    walk_forward_consistency: float
    robustness_passed: bool
    ablation_passed: bool
    out_of_sample_metrics: dict[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    MIN_FOLDS: ClassVar[int] = 8

    @property
    def passed(self) -> bool:
        return (
            self.bias_audit_passed
            and self.walk_forward_folds >= self.MIN_FOLDS
            and self.robustness_passed
            and self.ablation_passed
        )

    @property
    def failures(self) -> tuple[str, ...]:
        out: list[str] = []
        if not self.bias_audit_passed:
            out.append("bias audit failed")
        if self.walk_forward_folds < self.MIN_FOLDS:
            out.append(
                f"only {self.walk_forward_folds} walk-forward folds "
                f"(minimum {self.MIN_FOLDS})"
            )
        if not self.robustness_passed:
            out.append("robustness suite failed")
        if not self.ablation_passed:
            out.append("ablation test failed")
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "bias_audit_passed": self.bias_audit_passed,
            "walk_forward_folds": self.walk_forward_folds,
            "walk_forward_consistency": self.walk_forward_consistency,
            "robustness_passed": self.robustness_passed,
            "ablation_passed": self.ablation_passed,
            "out_of_sample_metrics": self.out_of_sample_metrics,
            "failures": list(self.failures),
            "notes": list(self.notes),
        }


@dataclass
class RegistryEntry:
    version: ModelVersion
    status: DeploymentStatus = DeploymentStatus.CANDIDATE
    validation: ValidationResult | None = None
    promoted_at: UnixNanos | None = None
    promoted_by: str = ""
    retired_at: UnixNanos | None = None
    retirement_reason: str = ""
    drift_breaches: int = 0

    @property
    def key(self) -> str:
        return self.version.key

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "model_id": str(self.version.model_id),
            "version": self.version.version,
            "model_type": self.version.model_type,
            "training_start": int(self.version.training_start),
            "training_end": int(self.version.training_end),
            "feature_set_id": self.version.feature_set_id,
            "feature_schema_hash": self.version.feature_schema_hash,
            "hyperparameters": self.version.hyperparameters,
            "training_metrics": self.version.training_metrics,
            "validation_metrics": self.version.validation_metrics,
            "code_sha": self.version.code_sha,
            "data_vintage_hash": self.version.data_vintage_hash,
            "status": self.status.value,
            "validation": self.validation.to_dict() if self.validation else None,
            "promoted_at": int(self.promoted_at) if self.promoted_at else None,
            "promoted_by": self.promoted_by,
            "retired_at": int(self.retired_at) if self.retired_at else None,
            "retirement_reason": self.retirement_reason,
            "drift_breaches": self.drift_breaches,
        }


class UnvalidatedModelError(RuntimeError):
    """Raised on an attempt to deploy a model that has not passed validation."""


class SchemaMismatchError(RuntimeError):
    """Raised when a model's feature schema does not match the current feature set."""


class ModelRegistry:
    """Tracks model artifacts and gates their promotion."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._entries: dict[str, RegistryEntry] = {}
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self.load()

    # --- registration -----------------------------------------------------------------
    def register(self, version: ModelVersion) -> RegistryEntry:
        """Register a newly trained artifact as a CANDIDATE.

        Re-registering the same key is refused: a model artifact is immutable, and
        silently replacing one would invalidate every prediction attributed to it.
        """
        if version.key in self._entries:
            raise ValueError(
                f"model {version.key} is already registered; artifacts are immutable. "
                "Register a new version rather than replacing one."
            )
        entry = RegistryEntry(version=version)
        self._entries[version.key] = entry
        return entry

    def get(self, key: str) -> RegistryEntry | None:
        return self._entries.get(key)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[RegistryEntry]:
        return iter(self._entries.values())

    # --- validation and promotion ------------------------------------------------------
    def record_validation(self, key: str, result: ValidationResult) -> RegistryEntry:
        entry = self._require(key)
        entry.validation = result
        if result.passed and entry.status is DeploymentStatus.CANDIDATE:
            entry.status = DeploymentStatus.VALIDATED
        return entry

    def promote(
        self,
        key: str,
        target: DeploymentStatus,
        *,
        ts: UnixNanos,
        authorised_by: str = "",
    ) -> RegistryEntry:
        """Advance a model's deployment status.

        The path is ``CANDIDATE -> VALIDATED -> SHADOW -> DEPLOYED``, and it cannot
        be skipped. Shadow deployment is the step most systems omit and the one that
        catches the most: a candidate runs live on real data at real timing and
        executes nothing, which surfaces offline/online feature differences and
        distribution shift the historical validation window did not contain.
        """
        entry = self._require(key)

        if target in (DeploymentStatus.SHADOW, DeploymentStatus.DEPLOYED) and (
            entry.validation is None or not entry.validation.passed
        ):
            failures = (
                ", ".join(entry.validation.failures)
                if entry.validation
                else "no validation recorded"
            )
            raise UnvalidatedModelError(f"cannot promote {key} to {target.value}: {failures}")

        if target is DeploymentStatus.DEPLOYED:
            if entry.status is not DeploymentStatus.SHADOW:
                raise UnvalidatedModelError(
                    f"cannot promote {key} straight to DEPLOYED from "
                    f"{entry.status.value}; a shadow period is required so live "
                    "feature computation and timing are exercised before capital is"
                )
            if not authorised_by.strip():
                raise UnvalidatedModelError(
                    "deploying a model requires a named authoriser; promotion to "
                    "live is a human decision (ADR-022)"
                )

        entry.status = target
        entry.promoted_at = ts
        entry.promoted_by = authorised_by
        return entry

    def retire(self, key: str, *, ts: UnixNanos, reason: str) -> RegistryEntry:
        entry = self._require(key)
        entry.status = DeploymentStatus.RETIRED
        entry.retired_at = ts
        entry.retirement_reason = reason
        return entry

    def record_drift_breach(self, key: str, *, auto_retire_at: int = 3) -> RegistryEntry:
        """Record a drift breach, retiring the model once they accumulate.

        Automatic rollback is always available and always tested; a model that keeps
        drifting is not one to keep in production while someone decides.
        """
        entry = self._require(key)
        entry.drift_breaches += 1
        if entry.drift_breaches >= auto_retire_at and entry.status.may_influence_trading:
            entry.status = DeploymentStatus.RETIRED
            entry.retirement_reason = f"{entry.drift_breaches} drift breaches"
        return entry

    # --- loading -----------------------------------------------------------------------
    def load_for_serving(self, key: str, *, feature_schema_hash: str) -> ModelVersion:
        """Fetch a model for inference, verifying its feature schema.

        A schema mismatch is a hard failure. Without this guard a feature refactor
        silently feeds the model misaligned inputs, and the result is plausible
        numbers with no error anywhere.
        """
        entry = self._require(key)
        if not entry.status.may_serve_predictions:
            raise UnvalidatedModelError(
                f"model {key} has status {entry.status.value} and may not serve predictions"
            )
        if entry.version.feature_schema_hash != feature_schema_hash:
            raise SchemaMismatchError(
                f"model {key} expects feature schema "
                f"{entry.version.feature_schema_hash!r} but the current feature set is "
                f"{feature_schema_hash!r}. Refusing to serve: mismatched features "
                "produce plausible numbers and no error."
            )
        return entry.version

    def deployed(self) -> tuple[RegistryEntry, ...]:
        return tuple(e for e in self if e.status is DeploymentStatus.DEPLOYED)

    def shadow(self) -> tuple[RegistryEntry, ...]:
        return tuple(e for e in self if e.status is DeploymentStatus.SHADOW)

    def latest_for(self, model_id: ModelId | str) -> RegistryEntry | None:
        """The most recently trained artifact for a model id.

        Ordered by training window end, because that is the model's identity.
        """
        matches = [e for e in self if str(e.version.model_id) == str(model_id)]
        if not matches:
            return None
        return max(matches, key=lambda e: int(e.version.training_end))

    def _require(self, key: str) -> RegistryEntry:
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"model {key} is not registered")
        return entry

    # --- persistence ---------------------------------------------------------------------
    def persist(self) -> int:
        if self._path is None:
            raise ValueError("registry has no path; construct with one to persist")
        with self._path.open("w", encoding="utf-8") as handle:
            for entry in self:
                handle.write(json.dumps(entry.to_dict()) + "\n")
        return len(self._entries)

    def load(self) -> int:
        if self._path is None or not self._path.exists():
            return 0
        self._entries.clear()
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            version = ModelVersion(
                model_id=ModelId(data["model_id"]),
                version=data["version"],
                model_type=data["model_type"],
                training_start=UnixNanos(data["training_start"]),
                training_end=UnixNanos(data["training_end"]),
                feature_set_id=data["feature_set_id"],
                feature_schema_hash=data["feature_schema_hash"],
                hyperparameters=data.get("hyperparameters") or {},
                training_metrics=data.get("training_metrics") or {},
                validation_metrics=data.get("validation_metrics") or {},
                created_at=UnixNanos(data["training_end"]),
                code_sha=data.get("code_sha", ""),
                data_vintage_hash=data.get("data_vintage_hash", ""),
            )
            validation_data = data.get("validation")
            validation = (
                ValidationResult(
                    bias_audit_passed=validation_data["bias_audit_passed"],
                    walk_forward_folds=validation_data["walk_forward_folds"],
                    walk_forward_consistency=validation_data["walk_forward_consistency"],
                    robustness_passed=validation_data["robustness_passed"],
                    ablation_passed=validation_data["ablation_passed"],
                    out_of_sample_metrics=validation_data.get("out_of_sample_metrics") or {},
                    notes=tuple(validation_data.get("notes") or ()),
                )
                if validation_data
                else None
            )
            self._entries[data["key"]] = RegistryEntry(
                version=version,
                status=DeploymentStatus(data["status"]),
                validation=validation,
                promoted_at=UnixNanos(data["promoted_at"]) if data.get("promoted_at") else None,
                promoted_by=data.get("promoted_by", ""),
                retired_at=UnixNanos(data["retired_at"]) if data.get("retired_at") else None,
                retirement_reason=data.get("retirement_reason", ""),
                drift_breaches=data.get("drift_breaches", 0),
            )
        return len(self._entries)

    def stats(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        for entry in self:
            by_status[entry.status.value] = by_status.get(entry.status.value, 0) + 1
        return {
            "total": len(self._entries),
            "by_status": by_status,
            "deployed": [e.key for e in self.deployed()],
            "shadow": [e.key for e in self.shadow()],
        }
