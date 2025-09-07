from flask import request, jsonify
from database.connection import test_connection
from database.operations import IoTDBOperations
from utils.data_utils import convert_to_json_serializable, parse_device_value
from config.settings import Config
import pandas as pd

def get_devices():
    """获取IoTDB中的所有设备"""
    try:
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            # 查询所有设备
            result = session.execute_query_statement("SHOW DEVICES root.noise_data.**")
            devices = []
            while result.has_next():
                record = result.next()
                device_path = str(record.get_fields()[0])
                # 提取设备名称（去掉root.noise_data.前缀）
                if device_path.startswith('root.noise_data.'):
                    device_name = device_path.replace('root.noise_data.', '')
                    devices.append({
                        'name': device_name,
                        'full_path': device_path
                    })
            
            return jsonify({
                'success': True,
                'devices': devices
            })
            
        except Exception as e:
            return jsonify({'error': f'获取设备列表失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取设备失败: {str(e)}'}), 500

def get_device_data():
    """获取指定设备的数据"""
    try:
        from utils.data_utils import convert_to_json_serializable, parse_device_data
        
        data = request.get_json()
        selected_devices = data.get('devices', [])
        start_time = data.get('start_time')
        end_time = data.get('end_time')
        limit = data.get('limit', 1000)
        
        if not selected_devices:
            return jsonify({'error': '请选择至少一个设备'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            device_data = {}
            overall_min_time = None
            overall_max_time = None
            overall_min_value = None
            overall_max_value = None
            
            # 首先验证数据是否存在
            existing_devices = _get_existing_devices(session)
            if not existing_devices:
                return jsonify({'error': '数据库中没有找到任何设备，请先导入数据'}), 400
            
            for device in selected_devices:
                device_data[device], device_stats = _process_single_device(
                    session, device, existing_devices, start_time, end_time, limit
                )
                
                # 更新总体范围
                if device_stats:
                    overall_min_time = _update_min(overall_min_time, device_stats['min_time'])
                    overall_max_time = _update_max(overall_max_time, device_stats['max_time'])
                    overall_min_value = _update_min(overall_min_value, device_stats['min_value'])
                    overall_max_value = _update_max(overall_max_value, device_stats['max_value'])
            
            return jsonify({
                'success': True,
                'data': convert_to_json_serializable(device_data),
                'time_info': convert_to_json_serializable({
                    'overall_min_time': overall_min_time,
                    'overall_max_time': overall_max_time,
                    'readable_min_time': pd.to_datetime(overall_min_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S') if overall_min_time else None,
                    'readable_max_time': pd.to_datetime(overall_max_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S') if overall_max_time else None
                }),
                'value_info': convert_to_json_serializable({
                    'overall_min_value': overall_min_value,
                    'overall_max_value': overall_max_value,
                    'value_range': overall_max_value - overall_min_value if overall_min_value is not None and overall_max_value is not None else 0
                })
            })
            
        except Exception as e:
            print(f"获取设备数据异常: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取设备数据失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取数据失败: {str(e)}'}), 500

def get_sliding_window_data():
    """获取滑动窗口数据"""
    try:
        from utils.data_utils import convert_to_json_serializable, parse_device_value
        
        data = request.get_json()
        selected_devices = data.get('devices', [])
        window_start = data.get('window_start')
        window_size = data.get('window_size', 1000)
        
        if not selected_devices:
            return jsonify({'error': '请选择至少一个设备'}), 400
        
        # 限制窗口大小
        if window_size > 30000:
            window_size = 30000
        elif window_size < 100:
            window_size = 100
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            device_data = {}
            overall_min_time = None
            overall_max_time = None
            overall_min_value = None
            overall_max_value = None
            
            for device in selected_devices:
                device_path = f"root.noise_data.{device}"
                
                # 修复：构建查询语句 - 明确查询value字段
                if window_start:
                    sql = f"SELECT value FROM {device_path} WHERE time >= {window_start} ORDER BY time LIMIT {window_size}"
                else:
                    sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {window_size}"
                
                timestamps, values, device_stats = _execute_device_query(session, sql, device)
                
                device_data[device] = {
                    'timestamps': timestamps,
                    'values': values,
                    'count': len(timestamps),
                    **device_stats
                }
                
                # 更新总体范围
                if device_stats['min_time']:
                    overall_min_time = _update_min(overall_min_time, device_stats['min_time'])
                    overall_max_time = _update_max(overall_max_time, device_stats['max_time'])
                    overall_min_value = _update_min(overall_min_value, device_stats['min_value'])
                    overall_max_value = _update_max(overall_max_value, device_stats['max_value'])
            
            return jsonify({
                'success': True,
                'data': convert_to_json_serializable(device_data),
                'window_info': {
                    'window_size': window_size,
                    'actual_data_points': sum(device['count'] for device in device_data.values()),
                    'window_start_time': overall_min_time,
                    'window_end_time': overall_max_time,
                    'readable_start_time': pd.to_datetime(overall_min_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S') if overall_min_time else None,
                    'readable_end_time': pd.to_datetime(overall_max_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S') if overall_max_time else None
                },
                'value_info': convert_to_json_serializable({
                    'overall_min_value': overall_min_value,
                    'overall_max_value': overall_max_value,
                    'value_range': overall_max_value - overall_min_value if overall_min_value is not None and overall_max_value is not None else 0
                })
            })
            
        except Exception as e:
            print(f"获取滑动窗口数据异常: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取滑动窗口数据失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取滑动窗口数据失败: {str(e)}'}), 500

def get_time_range():
    """获取数据的时间范围和数据间隔"""
    try:
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            min_time, max_time = _get_time_range_from_db(session)
            data_interval_seconds = _calculate_data_interval(session, min_time, max_time)
            
            # 添加可读的时间格式
            readable_min_time = pd.to_datetime(min_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S') if min_time else None
            readable_max_time = pd.to_datetime(max_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S') if max_time else None
            time_span_hours = round((max_time - min_time) / (1000 * 60 * 60), 2) if min_time and max_time and max_time > min_time else 0
            
            return jsonify({
                'success': True,
                'min_time': min_time,
                'max_time': max_time,
                'readable_min_time': readable_min_time,
                'readable_max_time': readable_max_time,
                'time_span_hours': time_span_hours,
                'data_interval_seconds': data_interval_seconds
            })
            
        except Exception as e:
            print(f"获取时间范围异常: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取时间范围失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取时间范围失败: {str(e)}'}), 500

# 辅助函数
def _get_existing_devices(session):
    """获取现有设备列表"""
    devices_sql = "SHOW DEVICES root.noise_data.**"
    devices_result = session.execute_query_statement(devices_sql)
    existing_devices = []
    while devices_result.has_next():
        record = devices_result.next()
        device_path = str(record.get_fields()[0])
        existing_devices.append(device_path)
    return existing_devices

def _process_single_device(session, device, existing_devices, start_time, end_time, limit):
    """处理单个设备的数据查询"""
    from utils.data_utils import parse_device_value
    
    device_path = f"root.noise_data.{device}"
    
    # 检查设备是否存在（检查基础设备路径）
    base_device_path = f"root.noise_data.{device}"
    if base_device_path not in existing_devices:
        return {
            'timestamps': [], 'values': [], 'count': 0,
            'min_time': None, 'max_time': None, 'min_value': None, 'max_value': None,
            'readable_min_time': None, 'readable_max_time': None
        }, None
    
    # 构建查询SQL
    sql = _build_device_query_sql(device_path, start_time, end_time, limit, session)
    timestamps, values, device_stats = _execute_device_query(session, sql, device)
    
    return {
        'timestamps': timestamps,
        'values': values,
        'count': len(timestamps),
        **device_stats
    }, device_stats

def _build_device_query_sql(device_path, start_time, end_time, limit, session):
    """构建设备查询SQL"""
    # 修复：确保查询的是.value字段，而不是整个设备路径
    if not device_path.endswith('.value'):
        device_path = f"{device_path}.value"
    
    if start_time and end_time:
        start_ts = int(start_time)
        end_ts = int(end_time)
        
        # 检查时间范围合理性
        device_min_time, device_max_time = _get_device_time_range(session, device_path)
        
        if device_min_time and device_max_time:
            if start_ts > device_max_time or end_ts < device_min_time:
                adjusted_start = max(start_ts, device_min_time)
                adjusted_end = min(end_ts, device_max_time)
                return f"SELECT value FROM {device_path} WHERE time >= {adjusted_start} AND time <= {adjusted_end} ORDER BY time LIMIT {limit}"
        
        return f"SELECT value FROM {device_path} WHERE time >= {start_ts} AND time <= {end_ts} ORDER BY time LIMIT {limit}"
    else:
        return f"SELECT value FROM {device_path} ORDER BY time DESC LIMIT {limit}"

def _execute_device_query(session, sql, device):
    """执行设备查询并解析数据"""
    from utils.data_utils import parse_device_value
    
    try:
        result = session.execute_query_statement(sql)
        timestamps = []
        values = []
        
        while result.has_next():
            record = result.next()
            timestamp = record.get_timestamp()
            
            # 修复：确保获取的是原始数据value字段，而不是异常标志
            fields = record.get_fields()
            if len(fields) > 0:
                # 查找value字段的数据（原始数据）
                for i, field in enumerate(fields):
                    # 检查字段名是否为value（原始数据）
                    field_name = record.get_fields()[i]
                    if hasattr(record, 'get_column_names') or 'value' in str(field_name):
                        value = parse_device_value(field)
                        timestamps.append(timestamp)
                        values.append(float(value))
                        break
                else:
                    # 如果没有找到value字段，取第一个字段
                    value = parse_device_value(fields[0])
                    timestamps.append(timestamp)
                    values.append(float(value))
        
        # 如果是倒序查询，需要反转数据
        if 'DESC' in sql:
            timestamps.reverse()
            values.reverse()
        
        # 计算统计信息
        device_stats = _calculate_device_stats(timestamps, values)
        
        return timestamps, values, device_stats
        
    except Exception as e:
        print(f"执行设备 {device} 查询失败: {e}")
        return [], [], {'min_time': None, 'max_time': None, 'min_value': None, 'max_value': None, 'readable_min_time': None, 'readable_max_time': None}

def _calculate_device_stats(timestamps, values):
    """计算设备统计信息"""
    if not timestamps or not values:
        return {
            'min_time': None, 'max_time': None, 'min_value': None, 'max_value': None,
            'readable_min_time': None, 'readable_max_time': None
        }
    
    min_time = min(timestamps)
    max_time = max(timestamps)
    min_value = float(min(values))
    max_value = float(max(values))
    
    return {
        'min_time': min_time,
        'max_time': max_time,
        'min_value': min_value,
        'max_value': max_value,
        'readable_min_time': pd.to_datetime(min_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S'),
        'readable_max_time': pd.to_datetime(max_time, unit='ms').strftime('%Y-%m-%d %H:%M:%S')
    }

def _get_device_time_range(session, device_path):
    """获取设备时间范围"""
    try:
        time_range_sql = f"SELECT MIN_TIME(*), MAX_TIME(*) FROM {device_path}"
        time_result = session.execute_query_statement(time_range_sql)
        
        if time_result.has_next():
            time_record = time_result.next()
            fields = time_record.get_fields()
            if len(fields) >= 2:
                device_min_time = int(fields[0].get_long_value())
                device_max_time = int(fields[1].get_long_value())
                return device_min_time, device_max_time
    except Exception as e:
        print(f"查询设备时间范围失败: {e}")
    
    return None, None

def _get_time_range_from_db(session):
    """从数据库获取时间范围"""
    # 修复：查询原始数据的时间范围
    min_sql = "SELECT MIN_TIME(value) FROM root.noise_data.**"
    max_sql = "SELECT MAX_TIME(value) FROM root.noise_data.**"
    
    min_result = session.execute_query_statement(min_sql)
    max_result = session.execute_query_statement(max_sql)
    
    min_time = None
    max_time = None
    
    if min_result.has_next():
        record = min_result.next()
        fields = record.get_fields()
        if fields and len(fields) > 0:
            min_time = int(fields[0].get_long_value())
    
    if max_result.has_next():
        record = max_result.next()
        fields = record.get_fields()
        if fields and len(fields) > 0:
            max_time = int(fields[0].get_long_value())
    
    # 备选方案
    if min_time is None or max_time is None:
        first_sql = "SELECT value FROM root.noise_data.** ORDER BY time ASC LIMIT 1"
        last_sql = "SELECT value FROM root.noise_data.** ORDER BY time DESC LIMIT 1"
        
        first_result = session.execute_query_statement(first_sql)
        if first_result.has_next():
            record = first_result.next()
            min_time = record.get_timestamp()
        
        last_result = session.execute_query_statement(last_sql)
        if last_result.has_next():
            record = last_result.next()
            max_time = record.get_timestamp()
    
    return min_time, max_time

def _calculate_data_interval(session, min_time, max_time):
    """计算数据间隔"""
    if not min_time or not max_time:
        return None
    
    try:
        # 修复：查询原始数据计算间隔
        sample_sql = "SELECT value FROM root.noise_data.** ORDER BY time ASC LIMIT 50"
        sample_result = session.execute_query_statement(sample_sql)
        
        timestamps = []
        while sample_result.has_next():
            record = sample_result.next()
            timestamps.append(record.get_timestamp())
        
        if len(timestamps) >= 2:
            intervals = []
            for i in range(1, len(timestamps)):
                interval_ms = timestamps[i] - timestamps[i-1]
                if interval_ms > 0:
                    intervals.append(interval_ms)
            
            if intervals:
                avg_interval_ms = sum(intervals) / len(intervals)
                return round(avg_interval_ms / 1000, 1)
    except Exception as e:
        print(f"计算数据间隔失败: {e}")
    
    return None

def _update_min(current_min, new_value):
    """更新最小值"""
    if new_value is None:
        return current_min
    return new_value if current_min is None else min(current_min, new_value)

def _update_max(current_max, new_value):
    """更新最大值"""
    if new_value is None:
        return current_max
    return new_value if current_max is None else max(current_max, new_value)
