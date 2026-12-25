"""Optional paper-inspired scheduling strategies (all disabled by default)."""

from __future__ import annotations

from .common import env_bool


def order_strategy_from_env():
    """Return the active waiting-queue ordering strategy, if any."""
    if env_bool("RSI_EWSJF_ENABLE", False):
        from .ewsjf import EWSJFStrategy

        return EWSJFStrategy.from_env()
    if env_bool("RSI_AGING_ENABLE", False):
        from .aging import AgingStrategy

        return AgingStrategy.from_env()
    return None


def ppas_from_env():
    """Return the optional P-PAS/P-PAS+ budget strategy, if enabled."""
    if not env_bool("RSI_PPAS_ENABLE", False):
        return None
    from .ppas import PPASStrategy

    return PPASStrategy.from_env()


def vel_from_env():
    """Return the optional VelServe tail-calibrated budget strategy, if enabled."""
    if not env_bool("RSI_VELSERVE_ENABLE", False):
        return None
    from .velserve import VelServeStrategy

    return VelServeStrategy.from_env()