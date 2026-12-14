
import pytest

from app.security.access_control import (
    UserRole,
    Sensitivity,
    normalize_access_rules,
    can_access_document,
    build_access_filter,
)


# --------------------------------------------------
# ROLE AND SENSITIVITY TESTS
# --------------------------------------------------

def test_all_expected_roles_exist():
    expected_roles = {
        "intern",
        "employee",
        "hr",
        "engineer",
        "finance_manager",
        "executive",
    }

    actual_roles = {role.value for role in UserRole}

    assert actual_roles == expected_roles


def test_all_sensitivity_levels_exist():
    expected_levels = {
        "public",
        "internal",
        "confidential",
        "restricted",
    }

    actual_levels = {level.value for level in Sensitivity}

    assert actual_levels == expected_levels


# --------------------------------------------------
# ACCESS RULE NORMALIZATION TESTS
# --------------------------------------------------

def test_missing_access_rules_default_to_restricted():
    result = normalize_access_rules(None)

    assert result == {
        "sensitivity": "restricted",
        "allowed_roles": [],
    }


def test_missing_allowed_roles_grants_no_access():
    result = normalize_access_rules({
        "sensitivity": "public",
    })

    assert result["allowed_roles"] == []


def test_access_rules_normalize_role_names():
    result = normalize_access_rules({
        "sensitivity": "public",
        "allowed_roles": [" INTERN ", "EMPLOYEE"],
    })

    assert result["allowed_roles"] == ["employee", "intern"]


def test_unknown_sensitivity_is_rejected():
    with pytest.raises(ValueError, match="Invalid sensitivity"):
        normalize_access_rules({
            "sensitivity": "top_secret",
            "allowed_roles": [],
        })


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="Unknown user roles"):
        normalize_access_rules({
            "sensitivity": "public",
            "allowed_roles": ["administrator"],
        })


def test_invalid_access_rules_type_is_rejected():
    with pytest.raises(TypeError, match="dictionary"):
        normalize_access_rules("public")


def test_roles_cannot_exceed_sensitivity_permissions():
    with pytest.raises(ValueError, match="cannot access"):
        normalize_access_rules({
            "sensitivity": "restricted",
            "allowed_roles": ["intern"],
        })


# --------------------------------------------------
# DOCUMENT ACCESS TESTS
# --------------------------------------------------

def test_intern_can_access_public_document():
    rules = {
        "sensitivity": "public",
        "allowed_roles": ["intern"],
    }

    assert can_access_document("intern", rules) is True


def test_intern_cannot_access_finance_document():
    rules = {
        "sensitivity": "restricted",
        "allowed_roles": ["finance_manager", "executive"],
    }

    assert can_access_document("intern", rules) is False


def test_finance_manager_can_access_finance_document():
    rules = {
        "sensitivity": "restricted",
        "allowed_roles": ["finance_manager", "executive"],
    }

    assert can_access_document("finance_manager", rules) is True


def test_executive_can_access_restricted_document():
    rules = {
        "sensitivity": "restricted",
        "allowed_roles": ["executive"],
    }

    assert can_access_document("executive", rules) is True


def test_employee_cannot_access_restricted_document():
    rules = {
        "sensitivity": "restricted",
        "allowed_roles": ["finance_manager", "executive"],
    }

    assert can_access_document("employee", rules) is False


def test_unknown_user_role_is_denied():
    assert can_access_document(
        "administrator",
        {"sensitivity": "public", "allowed_roles": ["intern"]},
    ) is False


def test_invalid_rules_fail_closed():
    assert can_access_document(
        "intern",
        {"sensitivity": "invalid", "allowed_roles": ["intern"]},
    ) is False


def test_missing_rules_deny_every_role():
    for role in UserRole:
        assert can_access_document(role.value, None) is False


# --------------------------------------------------
# CHROMADB FILTER TESTS
# --------------------------------------------------

def test_build_access_filter_for_finance_manager():
    result = build_access_filter("finance_manager")

    assert result == {
        "allowed_roles": {
            "$contains": "finance_manager"
        }
    }


def test_build_access_filter_normalizes_role():
    result = build_access_filter(" FINANCE_MANAGER ")

    assert result == {
        "allowed_roles": {
            "$contains": "finance_manager"
        }
    }


def test_unknown_role_cannot_build_access_filter():
    with pytest.raises(ValueError, match="Unknown user role"):
        build_access_filter("administrator")
