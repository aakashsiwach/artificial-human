"""Milestones 1-6 autonomous knowledge, intelligence, learning, coding, validation & controlled autonomy."""
from __future__ import annotations

from artificial_human.autonomy.autonomous_coder import (
    AutonomousCoder,
    ChangePlan,
    CodingAttemptResult,
    ImprovementTask,
    IsolatedCodingWorkspace,
)
from artificial_human.autonomy.code_intelligence import (
    ChangeImpactReport,
    CodebaseIndex,
    CodeSearchHit,
    ModuleAnalysis,
    PythonAstAnalyzer,
    RevisionDiffSummary,
    SymbolInfo,
)
from artificial_human.autonomy.controlled_autonomy import (
    AutonomyPipeline,
    ControlledAutonomyController,
    DeploymentVerificationResult,
    PRReviewReport,
    build_pr_review_report,
)
from artificial_human.autonomy.knowledge_access import (
    CrawledPage,
    DocsCrawler,
    GitHubKnowledgeClient,
    GitHubPermissions,
    IngestedRepository,
    RepositorySummary,
    validate_public_https_url,
)
from artificial_human.autonomy.persistent_learning import (
    KnowledgeEntry,
    LearningHistoryEvent,
    PersistentKnowledgeStore,
)
from artificial_human.autonomy.validation_engine import (
    BenchmarkComparison,
    ProcessIsolatedCheckRunner,
    SecurityAndDependencyScanner,
    SecurityFinding,
    SecurityScanReport,
    ValidationEngine,
    ValidationVerdict,
    measure_benchmark,
)

__all__ = [
    "AutonomousCoder",
    "AutonomyPipeline",
    "BenchmarkComparison",
    "ChangeImpactReport",
    "ChangePlan",
    "CodeSearchHit",
    "CodebaseIndex",
    "CodingAttemptResult",
    "ControlledAutonomyController",
    "CrawledPage",
    "DeploymentVerificationResult",
    "DocsCrawler",
    "GitHubKnowledgeClient",
    "GitHubPermissions",
    "ImprovementTask",
    "IngestedRepository",
    "IsolatedCodingWorkspace",
    "KnowledgeEntry",
    "LearningHistoryEvent",
    "ModuleAnalysis",
    "PRReviewReport",
    "PersistentKnowledgeStore",
    "ProcessIsolatedCheckRunner",
    "PythonAstAnalyzer",
    "RepositorySummary",
    "RevisionDiffSummary",
    "SecurityAndDependencyScanner",
    "SecurityFinding",
    "SecurityScanReport",
    "SymbolInfo",
    "ValidationEngine",
    "ValidationVerdict",
    "build_pr_review_report",
    "measure_benchmark",
    "validate_public_https_url",
]
