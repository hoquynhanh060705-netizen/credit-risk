"""Unit tests for Silver CLI commands."""
from pathlib import Path
import pytest
from unittest.mock import patch

from credit_risk.silver.cli import main
from credit_risk.silver.storage import SilverStorageResolver


def test_cli_help(capsys):
    """Verify CLI prints help when no arguments provided."""
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "Silver Layer Decision Support Pipeline CLI" in captured.out


def test_cli_verify_command(silver_resolver: SilverStorageResolver, capsys):
    """Verify CLI verify command calls verify_silver_release_publication."""
    code = main(["verify", "--release-id", "SREL_NONEXISTENT"])
    assert code != 0
    captured = capsys.readouterr()
    assert "Errors" in captured.out
