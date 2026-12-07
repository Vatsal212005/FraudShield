from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


def require_opaque_id(value: str) -> str:
    if value.isdigit() and 12 <= len(value) <= 19:
        raise ValueError("use an opaque token for identifiers")
    return value


OpaqueID = Annotated[
    str, StringConstraints(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.:-]+$"),
    AfterValidator(require_opaque_id),
]


class TransactionType(StrEnum):
    debit_card = "debit_card"
    crypto_purchase = "crypto_purchase"
    crypto_transfer = "crypto_transfer"


class RiskDomain(StrEnum):
    payment = "payment"
    crypto = "crypto"


class Decision(StrEnum):
    approve = "approve"
    manual_review = "manual_review"
    block = "block"


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    transaction_id: OpaqueID
    account_id: OpaqueID
    occurred_at: datetime
    account_opened_at: datetime
    transaction_type: TransactionType
    amount_usd: float = Field(gt=0, le=1e9, allow_inf_nan=False)
    device_id: OpaqueID
    merchant_id: OpaqueID | None = None
    wallet_id: OpaqueID | None = None
    recipient_wallet_id: OpaqueID | None = None
    country: Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")] | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    longitude: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    prior_auth_failed: bool = False

    @field_validator("occurred_at", "account_opened_at")
    @classmethod
    def normalize_time(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("a timezone offset is required")
        return value.astimezone(UTC)

    @field_validator("latitude", "longitude")
    @classmethod
    def coarsen_location(cls, value: float | None) -> float | None:
        return round(value, 1) if value is not None else None

    @model_validator(mode="after")
    def validate_requirements(self) -> Self:
        if self.account_opened_at > self.occurred_at:
            raise ValueError("account_opened_at must be at or before occurred_at")
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("latitude and longitude must be supplied together")
        if self.domain == RiskDomain.crypto and not self.wallet_id:
            raise ValueError("crypto events require wallet_id")
        if self.transaction_type == TransactionType.crypto_transfer and not self.recipient_wallet_id:
            raise ValueError("crypto transfers require recipient_wallet_id")
        if self.wallet_id and self.wallet_id == self.recipient_wallet_id:
            raise ValueError("wallet and recipient must differ")
        if self.domain == RiskDomain.payment and (self.wallet_id or self.recipient_wallet_id):
            raise ValueError("debit card events cannot include wallet identifiers")
        return self

    @property
    def domain(self) -> RiskDomain:
        if self.transaction_type == TransactionType.debit_card:
            return RiskDomain.payment
        return RiskDomain.crypto


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    review: float = Field(ge=0, le=1)
    block: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if self.review > self.block:
            raise ValueError("review must be at or below block")
        return self

    def decide(self, probability: float) -> Decision:
        if probability >= self.block:
            return Decision.block
        if probability >= self.review:
            return Decision.manual_review
        return Decision.approve
