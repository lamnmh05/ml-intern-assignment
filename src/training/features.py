"""
Feature extraction from raw columns in the suspicious session dataset.

This module provides pure, deterministic functions to extract numeric features
from raw data columns: event_ts, sensor_payload, granted_permissions, and client_ua.

Each parser:
- Accepts raw input or NaN/None
- Returns a dict of numeric features
- Never raises exceptions (tolerates malformed input)
- Returns NaN or defaults on parse failure
"""

import json
import re
from typing import Union, Dict
import numpy as np
import pandas as pd


# ============================================================================
# Permissions Parser
# ============================================================================

# Dangerous permissions set (conceptual Android permission names).
# These are mapped to lowercase dot-separated names found in the actual data:
# - loc.fine / loc.coarse -> ACCESS_FINE_LOCATION / ACCESS_COARSE_LOCATION
# - sms -> SEND_SMS / READ_SMS / WRITE_SMS
# - contacts -> READ_CONTACTS / WRITE_CONTACTS
# - camera -> CAMERA
# - phone.state -> READ_PHONE_STATE
# - storage.read -> READ_EXTERNAL_STORAGE
DANGEROUS_PERMISSIONS = {
    'ACCESS_FINE_LOCATION',
    'ACCESS_COARSE_LOCATION',
    'SEND_SMS',
    'READ_SMS',
    'WRITE_SMS',
    'READ_CONTACTS',
    'WRITE_CONTACTS',
    'CAMERA',
    'RECORD_AUDIO',
    'READ_EXTERNAL_STORAGE',
    'WRITE_EXTERNAL_STORAGE',
    'READ_PHONE_STATE',
    # Also include the actual lowercase names found in the data
    'LOC.FINE',
    'LOC.COARSE',
    'SMS',
    'CONTACTS',
    'PHONE.STATE',
    'STORAGE.READ',
}


def parse_permissions(perm_str: Union[str, None]) -> Dict[str, Union[int, float]]:
    """
    Extract permission-based features from a semicolon-separated permission list.

    Tolerates malformed input (empty strings, None, NaN, malformed separators)
    and returns a consistent feature dict with numeric values or NaN.

    Args:
        perm_str: Semicolon-separated permission string (e.g., "camera;sms;contacts")
                  or None/NaN for missing values.

    Returns:
        Dict with 9 keys:
        - permission_count: Total number of permissions (int)
        - has_location: 1 if any location permission present (int)
        - has_sms: 1 if any SMS permission present (int)
        - has_contacts: 1 if any contacts permission present (int)
        - has_camera: 1 if camera permission present (int)
        - has_microphone: 1 if microphone/audio permission present (int)
        - has_storage_read: 1 if any storage permission present (int)
        - has_phone_state: 1 if phone state permission present (int)
        - dangerous_permission_count: Count of dangerous permissions (int)

        On parse failure, all values become NaN.

    Examples:
        >>> parse_permissions("camera;sms;contacts")
        {'permission_count': 3, 'has_camera': 1, 'has_sms': 1, ...}
        
        >>> parse_permissions(None)
        {'permission_count': nan, 'has_camera': nan, ...}
        
        >>> parse_permissions(";;;")
        {'permission_count': nan, 'has_camera': nan, ...}
    """
    if not isinstance(perm_str, str):
        return _null_permission_features()

    try:
        # Split on semicolon, strip whitespace, uppercase, filter empty
        perm_list = [p.strip().upper() for p in perm_str.split(';') if p.strip()]

        if not perm_list:
            return _null_permission_features()

        # Create set for membership checks
        perm_set = set(perm_list)
        
        # Find dangerous permissions
        dangerous_perms = perm_set & DANGEROUS_PERMISSIONS

        # Check for specific permission types
        # Location: loc.fine, loc.coarse, or ACCESS_*LOCATION variants
        has_location = 1 if any(('LOC.FINE' in p or 'LOC.COARSE' in p or 'LOCATION' in p) for p in perm_set) else 0
        
        # SMS: sms, SEND_SMS, READ_SMS, WRITE_SMS
        has_sms = 1 if any('SMS' in p for p in perm_set) else 0
        
        # Contacts: contacts, READ_CONTACTS, WRITE_CONTACTS
        has_contacts = 1 if any('CONTACTS' in p for p in perm_set) else 0
        
        # Camera: camera, CAMERA
        has_camera = 1 if 'CAMERA' in perm_set else 0
        
        # Microphone: record, audio
        has_microphone = 1 if any('RECORD' in p or 'AUDIO' in p for p in perm_set) else 0
        
        # Storage read: storage.read, storage, READ_EXTERNAL_STORAGE
        has_storage_read = 1 if any('STORAGE' in p for p in perm_set) else 0
        
        # Phone state: phone.state, READ_PHONE_STATE
        has_phone_state = 1 if any('PHONE.STATE' in p or 'PHONE_STATE' in p for p in perm_set) else 0

        return {
            'permission_count': len(perm_list),
            'has_location': has_location,
            'has_sms': has_sms,
            'has_contacts': has_contacts,
            'has_camera': has_camera,
            'has_microphone': has_microphone,
            'has_storage_read': has_storage_read,
            'has_phone_state': has_phone_state,
            'dangerous_permission_count': len(dangerous_perms),
        }
    except Exception:
        # Catch any unexpected errors (type errors, encoding issues, etc.)
        return _null_permission_features()


def _null_permission_features() -> Dict[str, float]:
    """Return NaN features for missing or malformed permission data."""
    return {
        'permission_count': np.nan,
        'has_location': np.nan,
        'has_sms': np.nan,
        'has_contacts': np.nan,
        'has_camera': np.nan,
        'has_microphone': np.nan,
        'has_storage_read': np.nan,
        'has_phone_state': np.nan,
        'dangerous_permission_count': np.nan,
    }


# ============================================================================
# Event Timestamp Parser
# ============================================================================

def parse_event_ts(ts_str: Union[str, None]) -> Dict[str, Union[int, float]]:
    """
    Extract time-based features from an ISO 8601 timestamp.

    Tolerates malformed input (invalid formats, None, NaN, non-string types)
    and returns a consistent feature dict with numeric values or NaN.

    Args:
        ts_str: ISO 8601 timestamp string in UTC (e.g., "2024-01-15T14:32:00Z")
                or None/NaN for missing values.

    Returns:
        Dict with 5 keys:
        - hour_of_day: Hour component [0-23]
        - day_of_week: Day of week [0-6], where Monday=0, Sunday=6
        - is_weekend: 1 if Saturday/Sunday, 0 otherwise
        - day_of_month: Day of month [1-31]
        - unix_epoch_days: Days since Unix epoch (integer)

        On parse failure, all values become NaN.

    Examples:
        >>> parse_event_ts("2024-01-15T14:32:00Z")
        {'hour_of_day': 14, 'day_of_week': 0, 'is_weekend': 0, ...}
        
        >>> parse_event_ts("2024-01-20T10:00:00Z")  # Saturday
        {'hour_of_day': 10, 'day_of_week': 5, 'is_weekend': 1, ...}
        
        >>> parse_event_ts(None)
        {'hour_of_day': nan, 'day_of_week': nan, ...}
    """
    if not isinstance(ts_str, str):
        return _null_ts_features()

    try:
        dt = pd.to_datetime(ts_str, utc=True)
        if pd.isna(dt):
            return _null_ts_features()
        epoch = pd.Timestamp('1970-01-01', tz='UTC')
        days_since_epoch = (dt - epoch).days

        return {
            'hour_of_day': dt.hour,
            'day_of_week': dt.dayofweek,  # Monday=0, Sunday=6
            'is_weekend': 1 if dt.dayofweek >= 5 else 0,
            'day_of_month': dt.day,
            'unix_epoch_days': days_since_epoch,
        }
    except Exception:
        # Catch any parse errors (invalid format, etc.)
        return _null_ts_features()


def _null_ts_features() -> Dict[str, float]:
    """Return NaN features for missing or malformed timestamp data."""
    return {
        'hour_of_day': np.nan,
        'day_of_week': np.nan,
        'is_weekend': np.nan,
        'day_of_month': np.nan,
        'unix_epoch_days': np.nan,
    }


# ============================================================================
# Sensor Payload Parser
# ============================================================================

def parse_sensor_payload(payload_str: Union[str, None]) -> Dict[str, Union[int, float]]:
    """
    Extract sensor-based features from a JSON sensor payload.

    Tolerates malformed input (truncated JSON, invalid JSON, None, NaN, non-string types)
    and returns a consistent feature dict with numeric values or NaN.

    Supports multiple sensor naming conventions:
    - Full names: "accelerometer", "gyroscope", "gps", "compass"
    - Abbreviated names: "acc", "accel", "gyro", "mag", "compass", etc.
    - Supports both 'std' and 'var' (variance) for standard deviation

    Args:
        payload_str: JSON string containing sensor data (e.g., '{"accelerometer":{"mean":1.0,"std":0.1}}')
                     or None/NaN for missing values.

    Returns:
        Dict with 10 keys:
        - sensor_count: Number of unique sensors reporting
        - mean_of_means: Average of all sensor means
        - mean_of_stds: Average of all sensor standard deviations
        - stdev_of_means: Standard deviation of sensor means (consistency metric)
        - max_std: Maximum standard deviation across sensors
        - min_std: Minimum standard deviation across sensors
        - has_accelerometer: 1 if accelerometer present, 0 otherwise
        - has_gyroscope: 1 if gyroscope present, 0 otherwise
        - has_gps: 1 if GPS sensor present, 0 otherwise
        - has_compass: 1 if compass present, 0 otherwise

        On parse failure, all values become NaN.

    Examples:
        >>> parse_sensor_payload('{"accelerometer":{"mean":1.0,"std":0.1},"gyroscope":{"mean":0.5,"std":0.05}}')
        {'sensor_count': 2, 'mean_of_means': 0.75, ...}
        
        >>> parse_sensor_payload('{"acc":{"mean":1.0,"var":0.01},"gyro":{"mean":0.5,"var":0.0025}}')
        {'sensor_count': 2, 'mean_of_means': 0.75, ...}
        
        >>> parse_sensor_payload(None)
        {'sensor_count': nan, 'mean_of_means': nan, ...}
    """
    if not isinstance(payload_str, str):
        return _null_sensor_features()

    try:
        data = json.loads(payload_str)
        if not isinstance(data, dict):
            return _null_sensor_features()

        means = []
        stds = []
        sensors_present = set()

        for sensor_name, sensor_data in data.items():
            if isinstance(sensor_data, dict):
                sensor_name_lower = sensor_name.lower()
                sensors_present.add(sensor_name_lower)
                
                # Extract mean value
                if 'mean' in sensor_data:
                    try:
                        mean_val = float(sensor_data['mean'])
                        if np.isfinite(mean_val):
                            means.append(mean_val)
                    except (ValueError, TypeError):
                        pass
                
                # Extract std or variance value
                if 'std' in sensor_data:
                    try:
                        std_val = float(sensor_data['std'])
                        if np.isfinite(std_val) and std_val >= 0:
                            stds.append(std_val)
                    except (ValueError, TypeError):
                        pass
                elif 'var' in sensor_data:
                    # If variance present but not std, convert variance to std
                    try:
                        var_val = float(sensor_data['var'])
                        std_val = float(np.sqrt(var_val)) if var_val >= 0 else np.nan
                        if np.isfinite(std_val) and std_val >= 0:
                            stds.append(std_val)
                    except (ValueError, TypeError):
                        pass

        if not means or not stds:
            return _null_sensor_features()

        means_arr = np.array(means)
        stds_arr = np.array(stds)

        result = {
            'sensor_count': len(sensors_present),
            'mean_of_means': float(np.mean(means_arr)),
            'mean_of_stds': float(np.mean(stds_arr)),
            'stdev_of_means': float(np.std(means_arr)),
            'max_std': float(np.max(stds_arr)),
            'min_std': float(np.min(stds_arr)),
            'has_accelerometer': 1 if any(s in sensors_present for s in ('accelerometer', 'acc', 'accel')) else 0,
            'has_gyroscope': 1 if any(s in sensors_present for s in ('gyroscope', 'gyro', 'rot')) else 0,
            'has_gps': 1 if 'gps' in sensors_present else 0,
            'has_compass': 1 if any(s in sensors_present for s in ('compass', 'mag')) else 0,
        }
        return {key: value if np.isfinite(value) else np.nan for key, value in result.items()}
    except Exception:
        # Catch JSON parsing errors, invalid numeric conversions, etc.
        return _null_sensor_features()


def _null_sensor_features() -> Dict[str, float]:
    """Return NaN features for missing or malformed sensor data."""
    return {
        'sensor_count': np.nan,
        'mean_of_means': np.nan,
        'mean_of_stds': np.nan,
        'stdev_of_means': np.nan,
        'max_std': np.nan,
        'min_std': np.nan,
        'has_accelerometer': np.nan,
        'has_gyroscope': np.nan,
        'has_gps': np.nan,
        'has_compass': np.nan,
    }


# ============================================================================
# Client User-Agent Parser
# ============================================================================

def parse_client_ua(ua_str: Union[str, None]) -> Dict[str, int]:
    """
    Extract version and platform info from a client user-agent string.

    Tolerates multiple UA formats and malformed input (None, NaN, non-string types),
    returning a consistent feature dict with numeric codes or -1 for unknown.

    Args:
        ua_str: Client UA string in various formats:
                - "gcapp-4.0.8-STABLE os_a"
                - "GCApp/3.1.1 (os_c; build=stable)"
                - "OS_A GCApp v4.8.1 [stable]"
                or None/NaN for missing values.

    Returns:
        Dict with 4 keys:
        - app_version_major: Major version number, or -1 if not found
        - app_version_minor: Minor version number, or -1 if not found
        - build_channel_code: 0=stable, 1=beta, 2=dev, -1=unknown
        - os_family_code: 0=os_a, 1=os_b, 2=os_c, -1=unknown

        Unlike parse_permissions and parse_event_ts, unknown/missing values are -1
        (not NaN) because -1 is a meaningful code (indicating unknown), whereas
        NaN would be inconsistent with other integer features.

    Examples:
        >>> parse_client_ua("gcapp-4.0.8-STABLE os_a")
        {'app_version_major': 4, 'app_version_minor': 0, 'build_channel_code': 0, 'os_family_code': 0}
        
        >>> parse_client_ua("Unknown client string")
        {'app_version_major': -1, 'app_version_minor': -1, 'build_channel_code': -1, 'os_family_code': -1}
        
        >>> parse_client_ua(None)
        {'app_version_major': -1, 'app_version_minor': -1, 'build_channel_code': -1, 'os_family_code': -1}
    """
    if not isinstance(ua_str, str):
        return _null_ua_features()

    try:
        ua_upper = ua_str.upper()

        # Extract version: look for patterns like "4.0.8", "3.1", etc.
        version_match = re.search(r'(\d+)\.(\d+)(?:\.(\d+))?', ua_str)
        if version_match:
            major = int(version_match.group(1))
            minor = int(version_match.group(2))
        else:
            major, minor = -1, -1
            major_match = re.search(r'GCAPP[ /v-]*(\d+)\b', ua_str, re.IGNORECASE)
            if major_match:
                major = int(major_match.group(1))

        # Extract build channel (stable/beta/dev)
        build_channel = -1  # unknown
        if 'STABLE' in ua_upper:
            build_channel = 0
        elif 'BETA' in ua_upper:
            build_channel = 1
        elif 'DEV' in ua_upper or 'DEBUG' in ua_upper or 'INTERNAL' in ua_upper:
            build_channel = 2

        # Extract OS family
        os_family = -1  # unknown
        if 'OS_A' in ua_upper or 'OSA' in ua_upper:
            os_family = 0
        elif 'OS_B' in ua_upper or 'OSB' in ua_upper:
            os_family = 1
        elif 'OS_C' in ua_upper or 'OSC' in ua_upper:
            os_family = 2

        return {
            'app_version_major': major,
            'app_version_minor': minor,
            'build_channel_code': build_channel,
            'os_family_code': os_family,
        }
    except Exception:
        # Catch any unexpected errors
        return _null_ua_features()


def _null_ua_features() -> Dict[str, int]:
    """Return default features (all -1) for missing or malformed UA strings."""
    return {
        'app_version_major': -1,
        'app_version_minor': -1,
        'build_channel_code': -1,
        'os_family_code': -1,
    }
