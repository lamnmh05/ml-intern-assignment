"""
Unit tests for feature parsing functions.

Tests cover:
- Valid input handling
- Malformed input tolerance (no exceptions raised)
- Edge cases (empty, missing fields, type mismatches)
- Output consistency (expected keys, types, ranges)
"""

import json
import pandas as pd
import numpy as np
import pytest

from src.training.features import (
    parse_event_ts,
    parse_sensor_payload,
    parse_permissions,
    parse_client_ua,
)


# ============================================================================
# Tests for parse_sensor_payload
# ============================================================================

class TestParseSensorPayload:
    """Test suite for parse_sensor_payload function."""
    
    def test_valid_single_sensor(self):
        """Test parsing valid single-sensor JSON."""
        payload = '{"accelerometer": {"mean": 0.98, "std": 0.05}}'
        result = parse_sensor_payload(payload)
        
        assert result['sensor_count'] == 1
        assert result['mean_of_means'] == 0.98
        assert result['mean_of_stds'] == 0.05
        assert result['stdev_of_means'] == 0.0  # Only one mean, so std is 0
        assert result['has_accelerometer'] == 1
        assert result['has_gyroscope'] == 0
        assert result['has_gps'] == 0
        assert result['has_compass'] == 0
    
    def test_valid_multi_sensor(self):
        """Test parsing valid multi-sensor JSON."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "std": 0.1},
            "gyroscope": {"mean": 0.5, "std": 0.05},
            "gps": {"mean": 2.0, "std": 0.2}
        })
        result = parse_sensor_payload(payload)
        
        assert result['sensor_count'] == 3
        assert result['mean_of_means'] == pytest.approx((1.0 + 0.5 + 2.0) / 3)
        assert result['mean_of_stds'] == pytest.approx((0.1 + 0.05 + 0.2) / 3)
        assert result['has_accelerometer'] == 1
        assert result['has_gyroscope'] == 1
        assert result['has_gps'] == 1
        assert result['has_compass'] == 0
        assert result['max_std'] == 0.2
        assert result['min_std'] == 0.05
    
    def test_abbreviated_sensor_names(self):
        """Test parsing with abbreviated sensor names (actual data format)."""
        # Actual data uses: gyro, acc, mag, grav, rot, prox, light, baro, etc.
        payload = json.dumps({
            "acc": {"mean": 1.0, "var": 0.01},  # accelerometer abbreviated + variance
            "gyro": {"mean": 0.5, "var": 0.0025},  # gyroscope abbreviated + variance
            "mag": {"mean": 0.3, "var": 0.0001}  # compass/magnetometer
        })
        result = parse_sensor_payload(payload)
        
        assert result['sensor_count'] == 3
        assert result['has_accelerometer'] == 1
        assert result['has_gyroscope'] == 1
        assert result['has_compass'] == 1
        # Variance converted to std: sqrt(0.01)=0.1, sqrt(0.0025)=0.05, sqrt(0.0001)=0.01
        assert result['mean_of_stds'] == pytest.approx((0.1 + 0.05 + 0.01) / 3)
    
    def test_variance_to_std_conversion(self):
        """Test that variance is correctly converted to standard deviation."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "var": 0.09}  # var=0.09, so std=0.3
        })
        result = parse_sensor_payload(payload)
        
        assert result['sensor_count'] == 1
        assert result['mean_of_stds'] == pytest.approx(0.3)
        assert result['max_std'] == pytest.approx(0.3)
        assert result['min_std'] == pytest.approx(0.3)
    
    def test_all_sensors_present(self):
        """Test that all sensor flags can be set to 1."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "std": 0.1},
            "gyroscope": {"mean": 0.5, "std": 0.05},
            "gps": {"mean": 2.0, "std": 0.2},
            "compass": {"mean": 0.3, "std": 0.01}
        })
        result = parse_sensor_payload(payload)
        
        assert result['has_accelerometer'] == 1
        assert result['has_gyroscope'] == 1
        assert result['has_gps'] == 1
        assert result['has_compass'] == 1
        assert result['sensor_count'] == 4
    
    def test_case_insensitive_sensor_names(self):
        """Test that sensor names are case-insensitive."""
        payload = json.dumps({
            "ACCELEROMETER": {"mean": 1.0, "std": 0.1},
            "Gyroscope": {"mean": 0.5, "std": 0.05}
        })
        result = parse_sensor_payload(payload)
        
        assert result['has_accelerometer'] == 1
        assert result['has_gyroscope'] == 1
        assert result['sensor_count'] == 2
    
    def test_abbreviated_variations(self):
        """Test various abbreviated sensor name variations."""
        # Test 'accel' as accelerometer abbreviation
        payload = json.dumps({
            "accel": {"mean": 1.0, "std": 0.1},
            "rot": {"mean": 0.5, "std": 0.05}  # rot as gyroscope rotation sensor
        })
        result = parse_sensor_payload(payload)
        
        assert result['has_accelerometer'] == 1
        assert result['has_gyroscope'] == 1
        assert result['has_compass'] == 0
    
    def test_truncated_json(self):
        """Test that truncated JSON is handled gracefully."""
        payload = '{"accelerometer": {"mean": 1.0, "std": 0.1'  # Missing closing braces
        result = parse_sensor_payload(payload)
        
        # Should return NaN dict
        assert pd.isna(result['sensor_count'])
        assert pd.isna(result['mean_of_means'])
        assert pd.isna(result['mean_of_stds'])
    
    def test_malformed_json(self):
        """Test that malformed JSON is handled gracefully."""
        payload = 'not json at all {]'
        result = parse_sensor_payload(payload)
        
        assert pd.isna(result['sensor_count'])
        assert pd.isna(result['mean_of_means'])
    
    def test_empty_json_object(self):
        """Test that empty JSON object returns NaN."""
        payload = '{}'
        result = parse_sensor_payload(payload)
        
        # Empty object has no sensors and no numeric values
        assert pd.isna(result['sensor_count'])
        assert pd.isna(result['mean_of_means'])
    
    def test_json_with_missing_mean(self):
        """Test JSON where sensor has std but no mean."""
        payload = json.dumps({
            "accelerometer": {"std": 0.1}
        })
        result = parse_sensor_payload(payload)
        
        # No means available â†’ should return NaN
        assert pd.isna(result['sensor_count'])
    
    def test_json_with_missing_std_and_var(self):
        """Test JSON where sensor has mean but no std or var."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0}
        })
        result = parse_sensor_payload(payload)
        
        # No stds/vars available â†’ should return NaN
        assert pd.isna(result['sensor_count'])
    
    def test_json_with_non_numeric_values(self):
        """Test JSON where numeric values are strings."""
        payload = json.dumps({
            "accelerometer": {"mean": "not_a_number", "std": 0.1}
        })
        result = parse_sensor_payload(payload)
        
        # Invalid numeric values should be skipped
        # If we get one std but no valid mean, should return NaN
        assert pd.isna(result['sensor_count'])
    
    def test_json_with_mixed_valid_invalid_sensors(self):
        """Test JSON with some valid sensors and some invalid."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "std": 0.1},
            "invalid_sensor": {"mean": "not_a_number", "std": "also_not_a_number"},
            "gyroscope": {"mean": 0.5, "std": 0.05}
        })
        result = parse_sensor_payload(payload)
        
        # Should extract valid sensors (accelerometer, gyroscope) and ignore invalid
        assert result['sensor_count'] == 3  # All 3 sensors in keys, but only 2 have valid data
        assert result['mean_of_means'] == pytest.approx((1.0 + 0.5) / 2)
    
    def test_none_input(self):
        """Test that None input returns NaN dict."""
        result = parse_sensor_payload(None)
        
        assert pd.isna(result['sensor_count'])
        assert pd.isna(result['mean_of_means'])
        assert pd.isna(result['mean_of_stds'])
        assert pd.isna(result['stdev_of_means'])
        assert pd.isna(result['max_std'])
        assert pd.isna(result['min_std'])
        assert pd.isna(result['has_accelerometer'])
        assert pd.isna(result['has_gyroscope'])
        assert pd.isna(result['has_gps'])
        assert pd.isna(result['has_compass'])
    
    def test_nan_input(self):
        """Test that NaN input returns NaN dict."""
        result = parse_sensor_payload(np.nan)
        
        assert pd.isna(result['sensor_count'])
        assert pd.isna(result['mean_of_means'])
    
    def test_empty_string_input(self):
        """Test that empty string returns NaN dict."""
        result = parse_sensor_payload('')
        
        assert pd.isna(result['sensor_count'])
        assert pd.isna(result['mean_of_means'])
    
    def test_non_string_input(self):
        """Test that non-string input returns NaN dict."""
        result = parse_sensor_payload(123)
        assert pd.isna(result['sensor_count'])
        
        result = parse_sensor_payload([])
        assert pd.isna(result['sensor_count'])
        
        result = parse_sensor_payload({'mean': 1.0})
        assert pd.isna(result['sensor_count'])
    
    def test_json_not_dict(self):
        """Test that JSON that is not a dict returns NaN."""
        payload = json.dumps([1, 2, 3])  # Array, not object
        result = parse_sensor_payload(payload)
        
        assert pd.isna(result['sensor_count'])
    
    def test_output_dict_has_expected_keys(self):
        """Test that output dict always has exactly 10 expected keys."""
        expected_keys = {
            'sensor_count', 'mean_of_means', 'mean_of_stds', 'stdev_of_means',
            'max_std', 'min_std', 'has_accelerometer', 'has_gyroscope',
            'has_gps', 'has_compass'
        }
        
        # Test with valid input
        payload = '{"accelerometer": {"mean": 1.0, "std": 0.1}}'
        result = parse_sensor_payload(payload)
        assert set(result.keys()) == expected_keys
        
        # Test with invalid input
        result = parse_sensor_payload('invalid')
        assert set(result.keys()) == expected_keys
    
    def test_sensor_flags_are_binary(self):
        """Test that sensor flags are always 0 or 1."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "std": 0.1},
            "gyroscope": {"mean": 0.5, "std": 0.05}
        })
        result = parse_sensor_payload(payload)
        
        assert result['has_accelerometer'] in [0, 1]
        assert result['has_gyroscope'] in [0, 1]
        assert result['has_gps'] in [0, 1]
        assert result['has_compass'] in [0, 1]
    
    def test_max_std_ge_min_std(self):
        """Test that max_std >= min_std."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "std": 0.1},
            "gyroscope": {"mean": 0.5, "std": 0.05},
            "gps": {"mean": 2.0, "std": 0.2}
        })
        result = parse_sensor_payload(payload)
        
        assert result['max_std'] >= result['min_std']
        assert result['max_std'] == 0.2
        assert result['min_std'] == 0.05
    
    def test_means_are_non_negative(self):
        """Test that extracted means are plausible."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "std": 0.1},
            "gyroscope": {"mean": 0.5, "std": 0.05}
        })
        result = parse_sensor_payload(payload)
        
        assert result['mean_of_means'] > 0
        assert result['mean_of_stds'] > 0
        assert result['stdev_of_means'] >= 0
    
    def test_determinism(self):
        """Test that the same input always produces the same output."""
        payload = json.dumps({
            "accelerometer": {"mean": 1.0, "std": 0.1},
            "gyroscope": {"mean": 0.5, "std": 0.05}
        })
        
        result1 = parse_sensor_payload(payload)
        result2 = parse_sensor_payload(payload)
        
        assert result1 == result2
    
    def test_no_exceptions_raised(self):
        """Test that the function never raises exceptions."""
        test_cases = [
            None,
            np.nan,
            '',
            'not json',
            '{}',
            '{"incomplete": {',
            123,
            [],
            json.dumps({"accelerometer": {"mean": 1.0, "std": 0.1}}),
            json.dumps([1, 2, 3]),
            json.dumps({"mean": 1.0}),  # Non-dict value
            json.dumps({"acc": {"mean": 1.0, "var": 0.01}}),  # Abbreviated + variance
        ]
        
        for test_input in test_cases:
            try:
                result = parse_sensor_payload(test_input)
                # Verify result is a dict with expected keys
                assert isinstance(result, dict)
                assert len(result) == 10
            except Exception as e:
                pytest.fail(f"parse_sensor_payload raised exception for input {test_input}: {e}")


# ============================================================================
# Basic tests for other parsers
# ============================================================================

class TestParseEventTs:
    """Basic tests for parse_event_ts function."""
    
    def test_valid_timestamp(self):
        """Test parsing valid ISO 8601 timestamp."""
        result = parse_event_ts("2024-01-15T14:32:00Z")
        
        assert result['hour_of_day'] == 14
        assert result['day_of_week'] in range(0, 7)
        assert result['is_weekend'] in [0, 1]
        assert result['day_of_month'] == 15
        assert isinstance(result['unix_epoch_days'], (int, float))
    
    def test_malformed_timestamp(self):
        """Test that malformed timestamp returns NaN."""
        result = parse_event_ts("not a timestamp")
        assert pd.isna(result['hour_of_day'])
    
    def test_none_input(self):
        """Test that None returns NaN dict."""
        result = parse_event_ts(None)
        assert pd.isna(result['hour_of_day'])


class TestParsePermissions:
    """Basic tests for parse_permissions function."""
    
    def test_valid_permissions(self):
        """Test parsing valid permission list."""
        result = parse_permissions("INTERNET;CAMERA;READ_CONTACTS")
        
        assert result['permission_count'] == 3
        assert result['has_camera'] == 1
        assert result['has_contacts'] == 1
    
    def test_empty_permissions(self):
        """Test that empty string returns NaN."""
        result = parse_permissions("")
        assert pd.isna(result['permission_count'])
    
    def test_none_input(self):
        """Test that None returns NaN dict."""
        result = parse_permissions(None)
        assert pd.isna(result['permission_count'])


class TestParseClientUA:
    """Basic tests for parse_client_ua function."""
    
    def test_valid_ua_string(self):
        """Test parsing valid UA string."""
        result = parse_client_ua("gcapp-4.0.8-STABLE os_a")
        
        assert result['app_version_major'] == 4
        assert result['app_version_minor'] == 0
        assert result['build_channel_code'] == 0  # STABLE
        assert result['os_family_code'] == 0  # os_a
    
    def test_malformed_ua(self):
        """Test that malformed UA returns default values."""
        result = parse_client_ua("garbage")
        
        assert result['app_version_major'] == -1
        assert result['app_version_minor'] == -1
    
    def test_none_input(self):
        """Test that None returns default dict."""
        result = parse_client_ua(None)
        assert result['app_version_major'] == -1

