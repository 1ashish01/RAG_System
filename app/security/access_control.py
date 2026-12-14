
from enum import Enum
from typing import Any


# --------------------------------------------------
# USER ROLES
# --------------------------------------------------

class UserRole(str, Enum):
    INTERN = "intern"
    EMPLOYEE = "employee"
    HR = "hr"
    ENGINEER = "engineer"
    FINANCE_MANAGER = "finance_manager"
    EXECUTIVE = "executive"


# --------------------------------------------------
# DOCUMENT SENSITIVITY LEVELS
# --------------------------------------------------

class Sensitivity(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


# --------------------------------------------------
# DEFAULT ROLE ACCESS
# --------------------------------------------------

DEFAULT_ALLOWED_ROLES = {
    Sensitivity.PUBLIC: {
        UserRole.INTERN.value,
        UserRole.EMPLOYEE.value,
        UserRole.HR.value,
        UserRole.ENGINEER.value,
        UserRole.FINANCE_MANAGER.value,
        UserRole.EXECUTIVE.value,
    },
    Sensitivity.INTERNAL: {
        UserRole.EMPLOYEE.value,
        UserRole.HR.value,
        UserRole.ENGINEER.value,
        UserRole.FINANCE_MANAGER.value,
        UserRole.EXECUTIVE.value,
    },
    Sensitivity.CONFIDENTIAL: {
        UserRole.HR.value,
        UserRole.ENGINEER.value,
        UserRole.FINANCE_MANAGER.value,
        UserRole.EXECUTIVE.value,
    },
    Sensitivity.RESTRICTED: {
        UserRole.FINANCE_MANAGER.value,
        UserRole.EXECUTIVE.value,
    },
}


ALL_ROLES = {role.value for role in UserRole}


# --------------------------------------------------
# ACCESS RULE VALIDATION
# --------------------------------------------------

def normalize_access_rules(
    access_rules: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Validate and normalize document access rules.

    Security behavior:
    - Missing access rules default to restricted.
    - Missing allowed_roles results in no authorized roles.
    - Unknown roles or sensitivity levels are rejected.
    - Explicit roles cannot exceed the default permissions
      of the selected sensitivity level.
    """

    if access_rules is None:
        access_rules = {}

    if not isinstance(access_rules, dict):
        raise TypeError("Access rules must be a dictionary.")

    sensitivity_value = access_rules.get(
        "sensitivity",
        Sensitivity.RESTRICTED.value,
    )

    if not isinstance(sensitivity_value, str):
        raise TypeError("Sensitivity must be a string.")

    sensitivity_value = sensitivity_value.strip().lower()

    try:
        sensitivity = Sensitivity(sensitivity_value)
    except ValueError:
        raise ValueError(
            f"Invalid sensitivity level: {sensitivity_value}"
        )

    if "allowed_roles" not in access_rules:
        allowed_roles = set()
    else:
        roles = access_rules["allowed_roles"]

        if not isinstance(roles, (list, tuple, set)):
            raise TypeError("allowed_roles must be a list, tuple or set.")

        if any(not isinstance(role, str) for role in roles):
            raise TypeError("Every allowed role must be a string.")

        allowed_roles = {
            role.strip().lower()
            for role in roles
        }

    unknown_roles = allowed_roles - ALL_ROLES

    if unknown_roles:
        raise ValueError(
            f"Unknown user roles: {sorted(unknown_roles)}"
        )

    maximum_allowed_roles = DEFAULT_ALLOWED_ROLES[sensitivity]

    unauthorized_roles = allowed_roles - maximum_allowed_roles

    if unauthorized_roles:
        raise ValueError(
            f"Roles {sorted(unauthorized_roles)} cannot access "
            f"documents with sensitivity '{sensitivity.value}'."
        )

    return {
        "sensitivity": sensitivity.value,
        "allowed_roles": sorted(allowed_roles),
    }


# --------------------------------------------------
# PERMISSION CHECK
# --------------------------------------------------

def can_access_document(
    user_role: str,
    access_rules: dict[str, Any] | None,
) -> bool:
    """
    Check whether a user role can access a document.

    Invalid roles and invalid access rules fail closed.
    """

    if not isinstance(user_role, str):
        return False

    normalized_role = user_role.strip().lower()

    if normalized_role not in ALL_ROLES:
        return False

    try:
        normalized_rules = normalize_access_rules(access_rules)
    except (TypeError, ValueError):
        return False

    return normalized_role in normalized_rules["allowed_roles"]


# --------------------------------------------------
# CHROMADB FILTER PREPARATION
# --------------------------------------------------

def build_access_filter(user_role: str) -> dict:
    """
    Build a ChromaDB metadata filter for an authorized role.

    This filter must be applied during retrieval,
    before document content reaches the LLM.
    """

    if not isinstance(user_role, str):
        raise ValueError("Invalid user role.")

    normalized_role = user_role.strip().lower()

    if normalized_role not in ALL_ROLES:
        raise ValueError(f"Unknown user role: {user_role}")

    return {
        "allowed_roles": {
            "$contains": normalized_role
        }
    }
