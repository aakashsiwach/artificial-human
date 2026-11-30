"""Multi-tenant workspace isolation package."""
from __future__ import annotations

from artificial_human.workspace.tenant_isolation import (
    TenantQuota,
    TenantSpace,
    TenantWorkspaceManager,
)

__all__ = [
    "TenantQuota",
    "TenantSpace",
    "TenantWorkspaceManager",
]
