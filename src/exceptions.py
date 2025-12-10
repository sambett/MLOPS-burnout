"""
Custom exceptions for the ML pipeline.
"""


class ValidationError(Exception):
    """Raised when validation fails."""
    pass


class DataValidationError(ValidationError):
    """Raised when data validation fails."""
    pass


class ModelValidationError(ValidationError):
    """Raised when model validation fails."""
    pass


class ConfigurationError(Exception):
    """Raised when configuration is invalid."""
    pass


class PipelineError(Exception):
    """Raised when pipeline execution fails."""
    pass
