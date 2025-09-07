from flask import request, jsonify
import threading
from datetime import datetime
from database.connection import test_connection
from core.data_cleaning import data_cleaning_service
from utils.data_utils import convert_to_json_serializable, parse_device_value
from config.settings import Config
import pandas as pd
import numpy as np

# 使用全局数据清洗服务
def update_cleaning_progress(**kwargs):
    """更新数据清洗进度"""
    data_cleaning_service.update_progress(**kwargs)

def start_data_cleaning():
    """启动数据清洗"""
    try:
        data = request.get_json()
        device = data.get('device')
        chunk_size = data.get('chunk_size', 5000)
        window_size = data.get('window_size', 10)
        polynomial_degree = data.get('polynomial_degree', 2)
        
        if not device:
            return jsonify({'error': '请选择设备'}), 400
        
        if not (1000 <= chunk_size <= 20000):
            return jsonify({'error': '数据块大小应在1000-20000之间'}), 400
        
        success, message = data_cleaning_service.start_cleaning(
            device, chunk_size, window_size, polynomial_degree
        )
        
        if success:
            # 获取总数据量
            total_data_points = _get_device_total_count(device)
            return jsonify({
                'success': True,
                'message': message,
                'total_data_points': total_data_points
            })
        else:
            return jsonify({'error': message}), 400
        
    except Exception as e:
        return jsonify({'error': f'启动清洗失败: {str(e)}'}), 500

def get_cleaning_progress():
    """获取清洗进度"""
    progress = data_cleaning_service.get_progress()
    return jsonify({
        'success': True,
        'progress': progress
    })

def get_cleaning_comparison():
    """获取清洗前后数据对比"""
    try:
        data = request.get_json()
        device = data.get('device')
        window_start = data.get('window_start', 0)
        window_size = data.get('window_size', 1000)
        
        if not device:
            return jsonify({'error': '请指定设备'}), 400
        
        # 修复：确保window_start不为None
        if window_start is None:
            window_start = 0
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            result = _get_cleaning_comparison_data(session, device, window_start, window_size)
            serializable_result = convert_to_json_serializable(result)
            return jsonify({
                'success': True,
                'result': serializable_result
            })
            
        except Exception as e:
            print(f"获取清洗对比数据失败: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取对比数据失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取对比数据失败: {str(e)}'}), 500

def get_cleaning_statistics():
    """获取清洗统计信息"""
    try:
        data = request.get_json()
        device = data.get('device')
        
        if not device:
            return jsonify({'error': '请指定设备'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            statistics = _calculate_cleaning_statistics(session, device)
            return jsonify({
                'success': True,
                'statistics': statistics
            })
            
        except Exception as e:
            print(f"获取清洗统计失败: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取统计信息失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取统计信息失败: {str(e)}'}), 500

# 辅助函数
def _get_device_total_count(device):
    """获取设备总数据量"""
    try:
        session = test_connection()
        if session is None:
            return 0
        
        try:
            device_path = f"root.noise_data.{device}"
            count_sql = f"SELECT count(value) FROM {device_path}"
            count_result = session.execute_query_statement(count_sql)
            total_data_points = 0
            if count_result.has_next():
                record = count_result.next()
                count_field = record.get_fields()[0]
                if hasattr(count_field, 'get_long_value'):
                    total_data_points = int(count_field.get_long_value())
                elif hasattr(count_field, 'get_int_value'):
                    total_data_points = int(count_field.get_int_value())
            return total_data_points
        finally:
            session.close()
    except Exception as e:
        print(f"获取数据量失败: {e}")
        return 0

def _get_cleaning_comparison_data(session, device, window_start, window_size):
    """获取清洗前后对比数据"""
    device_path = f"root.noise_data.{device}"
    
    # 修复：确保window_start是有效的整数
    window_start = int(window_start) if window_start is not None else 0
    window_size = int(window_size) if window_size is not None else 1000
    
    # 查询原始数据 - 修复SQL语法
    if window_start > 0:
        original_sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {window_size} OFFSET {window_start}"
    else:
        original_sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {window_size}"
    
    print(f"执行查询SQL: {original_sql}")
    
    original_result = session.execute_query_statement(original_sql)
    
    timestamps = []
    original_values = []
    
    while original_result.has_next():
        record = original_result.next()
        timestamp = record.get_timestamp()
        try:
            value = parse_device_value(record.get_fields()[0])
            timestamps.append(timestamp)
            original_values.append(float(value))
        except Exception as e:
            print(f"解析原始数值失败: {e}")
            continue
    
    # 查询清洗后数据
    cleaned_values = []
    if len(timestamps) > 0:
        start_time = timestamps[0]
        end_time = timestamps[-1]
        
        try:
            cleaned_sql = f"SELECT cleaned_value FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
            cleaned_result = session.execute_query_statement(cleaned_sql)
            
            cleaned_dict = {}
            while cleaned_result.has_next():
                record = cleaned_result.next()
                timestamp = record.get_timestamp()
                try:
                    value = parse_device_value(record.get_fields()[0])
                    cleaned_dict[timestamp] = float(value)
                except Exception as e:
                    print(f"解析清洗数值失败: {e}")
                    continue
            
            # 匹配时间戳
            for ts in timestamps:
                cleaned_values.append(cleaned_dict.get(ts, None))
        
        except Exception as e:
            print(f"查询清洗数据失败: {e}")
            cleaned_values = [None] * len(timestamps)
    
    # 查询异常标志
    statistical_flags = [0] * len(timestamps)
    ml_flags = [0] * len(timestamps)
    
    if len(timestamps) > 0:
        start_time = timestamps[0]
        end_time = timestamps[-1]
        
        statistical_flags = _get_anomaly_flags(session, device_path, "Statistical_ZScore", timestamps, start_time, end_time)
        ml_flags = _get_anomaly_flags(session, device_path, "ML_IsolationForest", timestamps, start_time, end_time)
    
    return {
        'timestamps': timestamps,
        'original_values': original_values,
        'cleaned_values': cleaned_values,
        'statistical_flags': statistical_flags,
        'ml_flags': ml_flags
    }

def _get_anomaly_flags(session, device_path, flag_column, timestamps, start_time, end_time):
    """获取异常标志"""
    try:
        sql = f"SELECT {flag_column} FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
        result = session.execute_query_statement(sql)
        
        flag_dict = {}
        while result.has_next():
            record = result.next()
            timestamp = record.get_timestamp()
            try:
                flag_field = record.get_fields()[0]
                if hasattr(flag_field, 'get_int_value'):
                    flag = int(flag_field.get_int_value())
                elif hasattr(flag_field, 'get_long_value'):
                    flag = int(flag_field.get_long_value())
                else:
                    flag_value = parse_device_value(flag_field)
                    flag = int(float(flag_value)) if flag_value is not None else 0
                
                flag_dict[timestamp] = flag
            except Exception as e:
                print(f"解析异常标志失败: {e}")
                flag_dict[timestamp] = 0
        
        # 匹配时间戳
        flags = []
        for ts in timestamps:
            flags.append(flag_dict.get(ts, 0))
        
        return flags
        
    except Exception as e:
        print(f"查询异常标志失败: {e}")
        return [0] * len(timestamps)

def _calculate_cleaning_statistics(session, device):
    """计算清洗统计信息"""
    device_path = f"root.noise_data.{device}"
    
    # 统计原始数据总数
    count_sql = f"SELECT count(value) FROM {device_path}"
    count_result = session.execute_query_statement(count_sql)
    total_points = 0
    if count_result.has_next():
        record = count_result.next()
        count_field = record.get_fields()[0]
        if hasattr(count_field, 'get_long_value'):
            total_points = int(count_field.get_long_value())
        elif hasattr(count_field, 'get_int_value'):
            total_points = int(count_field.get_int_value())
    
    # 统计异常点数量
    statistical_anomalies = _count_anomalies(session, device_path, "Statistical_ZScore")
    ml_anomalies = _count_anomalies(session, device_path, "ML_IsolationForest")
    both_anomalies = _count_both_anomalies(session, device_path)
    
    # 统计清洗后数据数量
    cleaned_count = _count_cleaned_data(session, device_path)
    
    return {
        'total_points': int(total_points),
        'statistical_anomalies': int(statistical_anomalies),
        'ml_anomalies': int(ml_anomalies),
        'both_anomalies': int(both_anomalies),
        'cleaned_points': int(cleaned_count),
        'cleaning_rate': (cleaned_count / total_points * 100) if total_points > 0 else 0
    }

def _count_anomalies(session, device_path, flag_name):
    """统计异常点数量"""
    try:
        sql = f"SELECT count({flag_name}) FROM {device_path} WHERE {flag_name} = 1"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            count_field = record.get_fields()[0]
            if hasattr(count_field, 'get_long_value'):
                return int(count_field.get_long_value())
            elif hasattr(count_field, 'get_int_value'):
                return int(count_field.get_int_value())
            else:
                return 0
    except Exception as e:
        print(f"统计异常点失败: {e}")
    return 0

def _count_both_anomalies(session, device_path):
    """统计两种方法都检出的异常点"""
    try:
        sql = f"SELECT count(*) FROM {device_path} WHERE Statistical_ZScore = 1 AND ML_IsolationForest = 1"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            count_field = record.get_fields()[0]
            if hasattr(count_field, 'get_long_value'):
                return int(count_field.get_long_value())
            elif hasattr(count_field, 'get_int_value'):
                return int(count_field.get_int_value())
            else:
                return 0
    except Exception as e:
        print(f"统计共同异常点失败: {e}")
        return 0
    return 0

def _count_cleaned_data(session, device_path):
    """统计清洗后数据数量"""
    try:
        sql = f"SELECT count(cleaned_value) FROM {device_path}"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            count_field = record.get_fields()[0]
            if hasattr(count_field, 'get_long_value'):
                return int(count_field.get_long_value())
            elif hasattr(count_field, 'get_int_value'):
                return int(count_field.get_int_value())
            else:
                return 0
    except Exception as e:
        print(f"统计清洗数据失败: {e}")
    return 0
