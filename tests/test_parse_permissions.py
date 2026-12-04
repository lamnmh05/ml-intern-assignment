"""
Quick test to verify parse_permissions implementation.
"""

import numpy as np
import pandas as pd
from src.training.features import parse_permissions


def test_parse_permissions_valid_basic():
    """Test parse_permissions with a valid permission string."""
    result = parse_permissions("camera;sms;wifi.state")
    assert result['permission_count'] == 3
    assert result['has_camera'] == 1
    assert result['has_sms'] == 1
    assert result['has_contacts'] == 0
    assert 'dangerous_permission_count' in result


def test_parse_permissions_valid_dangerous():
    """Test parse_permissions correctly identifies dangerous permissions."""
    result = parse_permissions("loc.fine;camera;contacts")
    assert result['permission_count'] == 3
    assert result['has_location'] == 1
    assert result['has_camera'] == 1
    assert result['has_contacts'] == 1
    assert result['dangerous_permission_count'] == 3


def test_parse_permissions_valid_mixed_case():
    """Test parse_permissions with mixed case input."""
    result = parse_permissions("camera;wifi.state;contacts")
    assert result['permission_count'] == 3
    assert result['has_camera'] == 1
    assert result['has_contacts'] == 1


def test_parse_permissions_empty():
    """Test parse_permissions with empty string."""
    result = parse_permissions("")
    assert pd.isna(result['permission_count'])
    assert pd.isna(result['has_camera'])


def test_parse_permissions_malformed_separators():
    """Test parse_permissions with malformed separators."""
    result = parse_permissions(";;;")
    assert pd.isna(result['permission_count'])


def test_parse_permissions_whitespace():
    """Test parse_permissions handles whitespace."""
    result = parse_permissions("  camera  ;  sms  ;  wifi.state  ")
    assert result['permission_count'] == 3
    assert result['has_camera'] == 1
    assert result['has_sms'] == 1


def test_parse_permissions_none():
    """Test parse_permissions with None input."""
    result = parse_permissions(None)
    assert pd.isna(result['permission_count'])
    assert pd.isna(result['has_camera'])
    assert pd.isna(result['has_sms'])


def test_parse_permissions_nan():
    """Test parse_permissions with NaN input."""
    result = parse_permissions(np.nan)
    assert pd.isna(result['permission_count'])


def test_parse_permissions_non_string():
    """Test parse_permissions with non-string input."""
    result = parse_permissions(123)
    assert pd.isna(result['permission_count'])


def test_parse_permissions_all_keys_present():
    """Test that all expected keys are present in output."""
    result = parse_permissions("camera")
    expected_keys = {
        'permission_count',
        'has_location',
        'has_sms',
        'has_contacts',
        'has_camera',
        'has_microphone',
        'has_storage_read',
        'has_phone_state',
        'dangerous_permission_count',
    }
    assert set(result.keys()) == expected_keys


def test_parse_permissions_never_raises():
    """Test that parse_permissions never raises exceptions for any input."""
    test_inputs = [
        None,
        np.nan,
        "",
        ";;;",
        "camera",
        "camera;sms;wifi.state",
        123,
        [],
        {},
        "CAMERA\nSMS",  # Newline instead of semicolon
        "\x00CAMERA",  # Null byte
    ]
    
    for inp in test_inputs:
        try:
            result = parse_permissions(inp)
            assert isinstance(result, dict)
        except Exception as e:
            raise AssertionError(f"parse_permissions raised exception for input {repr(inp)}: {e}")


if __name__ == '__main__':
    # Quick manual test with actual data
    df = pd.read_csv('data/sessions_train.csv', nrows=5)
    
    print("Testing parse_permissions with actual data:")
    for idx, perm_str in enumerate(df['granted_permissions'].head(5)):
        result = parse_permissions(perm_str)
        print(f'Row {idx}: {perm_str}')
        print(f'  Result: {result}')
        print()
