"""Opt-in code-generation policies shared by the SSA emitters.

Every policy in this module is **disabled by default**.  None of the transforms
behind them has been validated numerically on real hardware yet, so enabling one
changes the generated source without a functional regression behind it.  A
policy can be switched on in three ways, in decreasing precedence:

1. an explicit policy object (or a plain ``bool``, or a mapping with the same
   field names) passed as a backend option::

       make(..., tail_peeling=TailPeelingPolicy(enabled=True))

2. the policy's environment variable set to ``1``
   (``NINETOOTHED_HOIST``, ``NINETOOTHED_TAIL_PEEL``);

3. the dataclass defaults, which keep the transform off.

``platforms`` restricts a policy to an explicit set of platform names (as
reported by ``TargetContext.as_metadata()["platform"]``); an empty set means
"every platform", which is only meaningful once the transform has a hardware
regression behind it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping


def _normalize_platforms(value: Any) -> frozenset[str]:
    if isinstance(value, str):
        value = (value,)

    platforms = frozenset(str(name) for name in value)

    if any(not name for name in platforms):
        raise ValueError("Platform names must be non-empty strings.")
    return platforms


@dataclass(frozen=True, kw_only=True)
class CSEHoistPolicy:
    """Hoisting of repeated sub-expressions out of generated masks.

    ``min_repeated_bytes`` is the shortest parenthesised sub-expression that is
    worth materialising into a local, measured on the rendered text.
    """

    enabled: bool = False
    min_repeated_bytes: int = 24
    platforms: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.min_repeated_bytes, int) or self.min_repeated_bytes < 1:
            raise ValueError("`min_repeated_bytes` must be a positive integer.")

        object.__setattr__(self, "platforms", _normalize_platforms(self.platforms))


@dataclass(frozen=True, kw_only=True)
class TailPeelingPolicy:
    """Splitting a masked load into a mask-free full-tile path and a tail path.

    ``min_mask_bytes`` keeps the transform away from masks that are too short to
    justify a second load; ``max_extra_ratio`` caps the extra bytes a single
    peel may add, relative to the bytes of the masked load it replaces.
    """

    enabled: bool = False
    min_mask_bytes: int = 64
    max_extra_ratio: float = 0.6
    platforms: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.min_mask_bytes, int) or self.min_mask_bytes < 0:
            raise ValueError("`min_mask_bytes` must be a non-negative integer.")

        if not isinstance(self.max_extra_ratio, (int, float)) or self.max_extra_ratio < 0:
            raise ValueError("`max_extra_ratio` must be a non-negative number.")

        object.__setattr__(self, "platforms", _normalize_platforms(self.platforms))


_POLICIES = {
    "cse_hoist": CSEHoistPolicy,
    "tail_peeling": TailPeelingPolicy,
}

_ENVIRONMENT = {
    "cse_hoist": "NINETOOTHED_HOIST",
    "tail_peeling": "NINETOOTHED_TAIL_PEEL",
}


def cse_hoist_policy(kernel) -> CSEHoistPolicy:
    """Resolved CSE-hoisting policy; ``enabled`` already honours ``platforms``."""
    return _resolve("cse_hoist", kernel)


def tail_peeling_policy(kernel) -> TailPeelingPolicy:
    """Resolved tail-peeling policy; ``enabled`` already honours ``platforms``."""
    return _resolve("tail_peeling", kernel)


def _resolve(key: str, kernel) -> Any:
    policy_type = _POLICIES[key]
    policy = _configured(key, kernel, policy_type)

    if policy is None:
        if os.environ.get(_ENVIRONMENT[key]) != "1":
            return policy_type()
        policy = policy_type(enabled=True)

    if not policy.enabled or not policy.platforms:
        return policy

    platform = _platform_name(kernel)

    if platform is not None and platform in policy.platforms:
        return policy
    return replace(policy, enabled=False)


def _configured(key: str, kernel, policy_type) -> Any:
    options = kernel.compiler_options.get("backend_options")

    if not isinstance(options, Mapping) or key not in options:
        return None

    raw = options[key]

    if isinstance(raw, policy_type):
        return raw

    if isinstance(raw, bool):
        return policy_type(enabled=raw)

    if isinstance(raw, Mapping):
        known = {item.name for item in fields(policy_type)}
        unknown = sorted(set(raw) - known)

        if unknown:
            names = ", ".join(f"`{name}`" for name in unknown)
            raise TypeError(f"Unsupported `{key}` policy field(s): {names}.")
        return policy_type(**dict(raw))

    raise TypeError(
        f"Backend option `{key}` must be a bool, a mapping, or a "
        f"`{policy_type.__name__}` instance."
    )


def _platform_name(kernel) -> str | None:
    target = kernel.compiler_options.get("target")

    if not isinstance(target, Mapping):
        return None

    platform = target.get("platform")
    return None if platform is None else str(platform)


__all__ = [
    "CSEHoistPolicy",
    "TailPeelingPolicy",
    "cse_hoist_policy",
    "tail_peeling_policy",
]
