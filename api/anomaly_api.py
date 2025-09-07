from flask import request, jsonify
import threading
from datetime import datetime
from data_manager import test_connection
from detection_algorithms import AnomalyDetector, analyze_data_characteristics
from utils.data_utils import convert_to_json_serializable, parse_device_value
from iotdb.utils.IoTDBConstants import TSDataType
import pandas as pd

# 全局变量存储异常检测进度
detection_progress = {
    'is_running': False,
    'overall_progress': 0,
    'overall_status': '未开始',
    'overall_completed': False,
    'statistical_progress': 0,
    'statistical_status': '等待开始',
    'ml_progress': 0,
    'ml_status': '等待开始',
    'current_device': None,
    'total_chunks': 0,
    'processed_chunks': 0,
    'start_time': None
}
detection_progress_lock = threading.Lock()

def update_detection_progress(overall=None, overall_status=None, stat_progress=None, stat_status=None, 
                            ml_progress=None, ml_status=None, completed=None):
    """更新异常检测进度"""
    global detection_progress
    with detection_progress_lock:
        if overall is not None:
            detection_progress['overall_progress'] = overall
        if overall_status is not None:
            detection_progress['overall_status'] = overall_status
        if stat_progress is not None:
            detection_progress['statistical_progress'] = stat_progress
        if stat_status is not None:
            detection_progress['statistical_status'] = stat_status
        if ml_progress is not None:
            detection_progress['ml_progress'] = ml_progress
        if ml_status is not None:
            detection_progress['ml_status'] = ml_status
        if completed is not None:
            detection_progress['overall_completed'] = completed

def analyze_data_characteristics_route():
    """分析数据特征，为异常检测提供参数建议"""
    try:
        data = request.get_json()
        device = data.get('device')
        limit = data.get('limit', 2000)
        
        if not device:
            return jsonify({'error': '请选择设备'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            device_path = f"root.noise_data.{device}"
            values = _get_device_sample_data(session, device_path, limit)
            
            if not values:
                return jsonify({'error': '设备没有可用数据'}), 400
            
            # 分析数据特征
            characteristics = analyze_data_characteristics(values)
            
            return jsonify({
                'success': True,
                'device': device,
                'characteristics': convert_to_json_serializable(characteristics),
                'sample_size': len(values)
            })
            
        except Exception as e:
            return jsonify({'error': f'分析数据特征失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'分析失败: {str(e)}'}), 500

def detect_anomalies():
    """执行异常检测"""
    try:
        data = request.get_json()
        selected_devices = data.get('devices', [])
        window_size = data.get('window_size', 100)
        contamination = data.get('contamination', 0.1)
        z_threshold = data.get('z_threshold', 3.0)
        overlap_ratio = data.get('overlap_ratio', 0.5)
        limit = data.get('limit', 5000)
        start_time = data.get('start_time')
        end_time = data.get('end_time')
        
        if not selected_devices:
            return jsonify({'error': '请选择至少一个设备'}), 400
        
        # 参数验证
        if not _validate_detection_parameters(window_size, contamination, z_threshold, overlap_ratio):
            return jsonify({'error': '参数范围不正确'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            detection_results = {}
            detector = AnomalyDetector(
                window_size=window_size,
                contamination=contamination,
                z_threshold=z_threshold
            )
            
            for device in selected_devices:
                print(f"\n=== 异常检测: {device} ===")
                result = _detect_device_anomalies(session, detector, device, start_time, end_time, limit, overlap_ratio)
                detection_results[device] = convert_to_json_serializable(result)
            
            return jsonify({
                'success': True,
                'detection_results': detection_results,
                'detection_parameters': {
                    'window_size': window_size,
                    'contamination': contamination,
                    'z_threshold': z_threshold,
                    'overlap_ratio': overlap_ratio,
                    'data_limit': limit
                }
            })
            
        except Exception as e:
            print(f"异常检测异常: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'异常检测失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'异常检测失败: {str(e)}'}), 500

def start_full_sequence_detection():
    """启动全序列异常检测"""
    try:
        data = request.get_json()
        device = data.get('device')
        chunk_size = data.get('chunk_size', 5000)
        window_size = data.get('window_size', 100)
        contamination = data.get('contamination', 0.1)
        z_threshold = data.get('z_threshold', 3.0)
        overlap_ratio = data.get('overlap_ratio', 0.5)
        
        if not device:
            return jsonify({'error': '请选择设备'}), 400
        
        if not (1000 <= chunk_size <= 20000):
            return jsonify({'error': '数据块大小应在1000-20000之间'}), 400
        
        global detection_progress
        with detection_progress_lock:
            # 检查检测状态时要考虑已完成的情况
            if detection_progress['is_running'] and not detection_progress['overall_completed']:
                return jsonify({'error': '检测正在进行中，请稍候'}), 400
            
            # 重置检测进度
            detection_progress = {
                'is_running': True,
                'overall_progress': 0,
                'overall_status': '正在准备...',
                'overall_completed': False,
                'statistical_progress': 0,
                'statistical_status': '等待开始',
                'ml_progress': 0,
                'ml_status': '等待开始',
                'current_device': device,
                'total_chunks': 0,
                'processed_chunks': 0,
                'start_time': datetime.now()
            }
        
        # 启动后台检测任务
        def detection_task():
            try:
                from api.detection_engine import perform_full_sequence_detection
                perform_full_sequence_detection(device, chunk_size, window_size, 
                                               contamination, z_threshold, overlap_ratio)
            except Exception as e:
                print(f"检测任务异常: {e}")
                update_detection_progress(overall_status=f'检测失败: {str(e)}', completed=True)
            finally:
                # 确保在任务完成后重置运行状态
                with detection_progress_lock:
                    detection_progress['is_running'] = False
        
        thread = threading.Thread(target=detection_task)
        thread.daemon = True
        thread.start()
        
        # 获取总数据量
        total_data_points = _get_device_total_count(device)
        
        return jsonify({
            'success': True,
            'message': '异常检测已启动',
            'total_data_points': total_data_points
        })
        
    except Exception as e:
        print(f"启动检测异常: {e}")
        import traceback
        traceback.print_exc()
        # 确保在异常时重置运行状态
        with detection_progress_lock:
            detection_progress['is_running'] = False
        return jsonify({'error': f'启动检测失败: {str(e)}'}), 500

def get_detection_progress():
    """获取检测进度"""
    global detection_progress
    with detection_progress_lock:
        # 计算总体进度
        if detection_progress['overall_completed']:
            overall_progress = 100
        else:
            prep_progress = min(detection_progress['overall_progress'], 10)
            stat_contrib = (detection_progress['statistical_progress'] * 0.45)
            ml_contrib = (detection_progress['ml_progress'] * 0.45)
            overall_progress = prep_progress + stat_contrib + ml_contrib
        
        # 如果检测已完成，确保状态正确
        progress_data = detection_progress.copy()
        if progress_data['overall_completed']:
            progress_data['is_running'] = False
        
        return jsonify({
            'success': True,
            'progress': {
                'overall_progress': overall_progress,
                'overall_status': progress_data['overall_status'],
                'overall_completed': progress_data['overall_completed'],
                'statistical_progress': progress_data['statistical_progress'],
                'statistical_status': progress_data['statistical_status'],
                'ml_progress': progress_data['ml_progress'],
                'ml_status': progress_data['ml_status'],
                'is_running': progress_data['is_running']
            }
        })

def get_detection_results_window():
    """获取检测结果窗口数据"""
    try:
        data = request.get_json()
        device = data.get('device')
        window_start = data.get('window_start', 0)
        window_size = data.get('window_size', 1000)
        
        if not device:
            return jsonify({'error': '请指定设备'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            result = _get_detection_window_data(session, device, window_start, window_size)
            # 确保结果可以JSON序列化
            serializable_result = convert_to_json_serializable(result)
            return jsonify({
                'success': True,
                'result': serializable_result
            })
            
        except Exception as e:
            print(f"获取检测结果窗口失败: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取结果窗口失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取结果窗口失败: {str(e)}'}), 500

def get_detection_statistics():
    """获取检测统计信息"""
    try:
        data = request.get_json()
        device = data.get('device')
        
        if not device:
            return jsonify({'error': '请指定设备'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            statistics = _calculate_detection_statistics(session, device)
            return jsonify({
                'success': True,
                'statistics': statistics
            })
            
        except Exception as e:
            print(f"获取检测统计失败: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取统计信息失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取统计信息失败: {str(e)}'}), 500

# 辅助函数
def _get_device_sample_data(session, device_path, limit):
    """获取设备样本数据"""
    # 确保查询原始数据而不是异常标志
    sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {limit}"
    result = session.execute_query_statement(sql)
    
    values = []
    while result.has_next():
        record = result.next()
        try:
            value = parse_device_value(record.get_fields()[0])
            values.append(float(value))
        except Exception as e:
            print(f"解析数值失败: {e}")
            continue
    
    return values

def _validate_detection_parameters(window_size, contamination, z_threshold, overlap_ratio):
    """验证检测参数"""
    if not (20 <= window_size <= 1000):
        return False
    if not (0.01 <= contamination <= 0.5):
        return False
    if not (1.0 <= z_threshold <= 5.0):
        return False
    if not (0.0 <= overlap_ratio <= 0.9):
        return False
    return True

def _detect_device_anomalies(session, detector, device, start_time, end_time, limit, overlap_ratio):
    """检测单个设备的异常"""
    # 查询原始数据路径
    device_path = f"root.noise_data.{device}"
    
    # 构建查询语句 - 明确查询value字段
    if start_time and end_time:
        start_ts = int(start_time)
        end_ts = int(end_time)
        sql = f"SELECT value FROM {device_path} WHERE time >= {start_ts} AND time <= {end_ts} ORDER BY time LIMIT {limit}"
    else:
        sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {limit}"
    
    print(f"查询SQL: {sql}")
    
    try:
        result = session.execute_query_statement(sql)
        timestamps = []
        values = []
        
        while result.has_next():
            record = result.next()
            timestamp = record.get_timestamp()
            
            try:
                value = parse_device_value(record.get_fields()[0])
                timestamps.append(timestamp)
                values.append(float(value))
            except Exception as e:
                print(f"解析数值失败: {e}")
                continue
        
        if not timestamps or not values:
            return {
                'error': '设备没有可用数据',
                'data_points': 0
            }
        
        print(f"设备 {device}: 获取到 {len(timestamps)} 个数据点")
        
        # 执行异常检测
        anomaly_result = detector.sliding_window_detection(timestamps, values, overlap_ratio)
        
        print(f"异常检测完成:")
        print(f"  统计方法检测出异常: {len(anomaly_result['statistical_anomalies'])} 个")
        print(f"  机器学习方法检测出异常: {len(anomaly_result['ml_anomalies'])} 个")
        print(f"  总异常点: {len(anomaly_result['combined_anomalies'])} 个")
        
        return anomaly_result
        
    except Exception as e:
        print(f"设备 {device} 异常检测失败: {e}")
        return {
            'error': f'异常检测失败: {str(e)}',
            'data_points': 0
        }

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
                # 确保返回Python int类型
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

def _get_detection_window_data(session, device, window_start, window_size):
    """获取检测结果窗口数据"""
    device_path = f"root.noise_data.{device}"
    
    # 查询原始数据 - 明确查询value字段
    data_sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {window_size} OFFSET {window_start}"
    data_result = session.execute_query_statement(data_sql)
    
    timestamps = []
    values = []
    
    while data_result.has_next():
        record = data_result.next()
        timestamp = record.get_timestamp()
        try:
            value = parse_device_value(record.get_fields()[0])
            timestamps.append(timestamp)
            values.append(float(value))
        except Exception as e:
            print(f"解析数值失败: {e}")
            continue
    
    # 查询异常标志 - 明确查询异常标志字段
    statistical_flags = [0] * len(timestamps)
    ml_flags = [0] * len(timestamps)
    
    if len(timestamps) > 0:
        start_time = timestamps[0]
        end_time = timestamps[-1]
        
        # 查询统计方法异常标志
        statistical_flags = _get_anomaly_flags(session, device_path, "Statistical_ZScore", timestamps, start_time, end_time)
        
        # 查询机器学习异常标志
        ml_flags = _get_anomaly_flags(session, device_path, "ML_IsolationForest", timestamps, start_time, end_time)
    
    return {
        'timestamps': timestamps,
        'values': values,
        'statistical_flags': statistical_flags,
        'ml_flags': ml_flags
    }

def _get_anomaly_flags(session, device_path, flag_column, timestamps, start_time, end_time):
    """获取异常标志"""
    try:
        # 明确查询指定的异常标志列
        sql = f"SELECT {flag_column} FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
        result = session.execute_query_statement(sql)
        
        flag_dict = {}
        while result.has_next():
            record = result.next()
            timestamp = record.get_timestamp()
            try:
                # 确保异常标志值转换为Python int类型
                flag_field = record.get_fields()[0]
                if hasattr(flag_field, 'get_int_value'):
                    flag = int(flag_field.get_int_value())
                elif hasattr(flag_field, 'get_long_value'):
                    flag = int(flag_field.get_long_value())
                else:
                    # 尝试解析为整数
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

def _calculate_detection_statistics(session, device):
    """计算检测统计信息"""
    device_path = f"root.noise_data.{device}"
    
    # 统计原始数据总数
    count_sql = f"SELECT count(value) FROM {device_path}"
    count_result = session.execute_query_statement(count_sql)
    total_points = 0
    if count_result.has_next():
        record = count_result.next()
        # 确保返回Python int类型
        count_field = record.get_fields()[0]
        if hasattr(count_field, 'get_long_value'):
            total_points = int(count_field.get_long_value())
        elif hasattr(count_field, 'get_int_value'):
            total_points = int(count_field.get_int_value())
    
    # 统计异常点 - 明确查询异常标志列
    statistical_anomalies = _count_anomalies(session, device_path, "Statistical_ZScore")
    ml_anomalies = _count_anomalies(session, device_path, "ML_IsolationForest")
    both_anomalies = _count_both_anomalies(session, device_path)
    
    return {
        'total_points': int(total_points),
        'statistical_anomalies': int(statistical_anomalies),
        'ml_anomalies': int(ml_anomalies),
        'both_anomalies': int(both_anomalies)
    }

def _count_anomalies(session, device_path, flag_name):
    """统计异常点数量"""
    try:
        sql = f"SELECT count({flag_name}) FROM {device_path} WHERE {flag_name} = 1"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            # 确保返回Python int类型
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
        # 查询两种标志都为1的记录数
        sql = f"SELECT count(*) FROM {device_path} WHERE Statistical_ZScore = 1 AND ML_IsolationForest = 1"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            # 确保返回Python int类型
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