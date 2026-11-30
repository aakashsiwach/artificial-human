"""User-owned GitHub and Bitbucket code-hosting integrations."""
from __future__ import annotations

from artificial_human.integrations.bitbucket import (
    BitbucketCloudClient,
    BitbucketPermissions,
    BitbucketPullRequest,
    BitbucketRepository,
)
from artificial_human.integrations.github_user import (
    UserGitHubClient,
    UserGitHubPermissions,
)

__all__ = [
    "BitbucketCloudClient",
    "BitbucketPermissions",
    "BitbucketPullRequest",
    "BitbucketRepository",
    "UserGitHubClient",
    "UserGitHubPermissions",
]
