import threading
from database.connection import test_connection
from core.detection_algorithms import HybridAnomalyDetector
from utils.data_utils import parse_device_value
from iotdb.utils.IoTDBConstants import TSDataType

def perform_full_sequence_detection(device, chunk_size, window_size, contamination, z_threshold, overlap_ratio):
    """执行全序列异常检测"""
    from api.anomaly_api import update_detection_progress
    
    session = test_connection()
    if session is None:
        update_detection_progress(overall_status='IoTDB连接失败', overall_completed=True)
        return
    
    try:
        # 查询原始数据路径（SQL路径只到设备级别）
        device_path = f"root.noise_data.{device}"
        
        # 1. 获取总数据量
        update_detection_progress(overall_status='统计数据量...')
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
        
        if total_data_points == 0:
            update_detection_progress(overall_status='设备没有数据', overall_completed=True)
            return
        
        # 计算分块数量
        total_chunks = (total_data_points + chunk_size - 1) // chunk_size
        
        print(f"开始检测设备 {device}，总数据点: {total_data_points}，分块数: {total_chunks}")
        
        # 2. 检查异常标志时间序列是否存在
        update_detection_progress(overall=5, overall_status='检查异常标志时间序列...')
        
        # 检查并重置异常标志（如果需要）
        _reset_anomaly_flags_if_needed(session, device_path)
        
        # 3. 分块处理数据
        update_detection_progress(overall=10, overall_status='开始分块检测...')
        
        # 并行检测：统计方法和机器学习方法
        def statistical_detection():
            detect_chunks_statistical(device, chunk_size, window_size, z_threshold, overlap_ratio, total_chunks)
        
        def ml_detection():
            detect_chunks_ml(device, chunk_size, window_size, contamination, overlap_ratio, total_chunks)
        
        # 启动两个并行线程
        stat_thread = threading.Thread(target=statistical_detection)
        ml_thread = threading.Thread(target=ml_detection)
        
        stat_thread.start()
        ml_thread.start()
        
        # 等待两个线程完成
        stat_thread.join()
        ml_thread.join()
        
        # 4. 完成检测
        update_detection_progress(overall=100, overall_status='检测完成', overall_completed=True)
        print(f"设备 {device} 异常检测完成")
        
    except Exception as e:
        print(f"检测异常: {e}")
        import traceback
        traceback.print_exc()
        update_detection_progress(overall_status=f'检测失败: {str(e)}', overall_completed=True)
    finally:
        session.close()
        # 确保在检测完成后重置运行状态
        from api.anomaly_api import detection_progress, detection_progress_lock
        with detection_progress_lock:
            detection_progress['is_running'] = False

def _reset_anomaly_flags_if_needed(session, device_path):
    """重置异常标志（如果需要的话）"""
    try:
        # 检查异常标志时间序列是否存在且有数据
        try:
            stat_count_sql = f"SELECT count(Statistical_ZScore) FROM {device_path}"
            stat_result = session.execute_query_statement(stat_count_sql)
            stat_count = 0
            if stat_result.has_next():
                record = stat_result.next()
                # 确保返回Python int类型
                count_field = record.get_fields()[0]
                if hasattr(count_field, 'get_long_value'):
                    stat_count = int(count_field.get_long_value())
                elif hasattr(count_field, 'get_int_value'):
                    stat_count = int(count_field.get_int_value())
            
            ml_count_sql = f"SELECT count(ML_IsolationForest) FROM {device_path}"
            ml_result = session.execute_query_statement(ml_count_sql)
            ml_count = 0
            if ml_result.has_next():
                record = ml_result.next()
                # 确保返回Python int类型
                count_field = record.get_fields()[0]
                if hasattr(count_field, 'get_long_value'):
                    ml_count = int(count_field.get_long_value())
                elif hasattr(count_field, 'get_int_value'):
                    ml_count = int(count_field.get_int_value())
            
            # 获取原始数据数量
            device_count_sql = f"SELECT count(value) FROM {device_path}"
            device_result = session.execute_query_statement(device_count_sql)
            device_count = 0
            if device_result.has_next():
                record = device_result.next()
                # 确保返回Python int类型
                count_field = record.get_fields()[0]
                if hasattr(count_field, 'get_long_value'):
                    device_count = int(count_field.get_long_value())
                elif hasattr(count_field, 'get_int_value'):
                    device_count = int(count_field.get_int_value())
            
            print(f"数据量检查: 原始数据={device_count}, 统计标志={stat_count}, ML标志={ml_count}")
            
            # 如果异常标志数据量与原始数据不匹配，说明需要重置
            if stat_count != device_count or ml_count != device_count:
                print("异常标志数据不完整，执行重置...")
                
                # 重置统计方法标志为0 - 使用INSERT语句重置所有标志
                try:
                    # 获取所有原始数据的时间戳
                    timestamp_sql = f"SELECT value FROM {device_path}"
                    timestamp_result = session.execute_query_statement(timestamp_sql)
                    
                    reset_count = 0
                    while timestamp_result.has_next():
                        record = timestamp_result.next()
                        timestamp = record.get_timestamp()
                        # 使用INSERT语句将标志重置为0
                        reset_sql = f"INSERT INTO {device_path}(timestamp, Statistical_ZScore) VALUES({timestamp}, 0)"
                        try:
                            session.execute_non_query_statement(reset_sql)
                            reset_count += 1
                        except Exception as e:
                            print(f"重置统计标志失败 {timestamp}: {e}")
                    
                    print(f"✓ 统计方法异常标志已重置，共重置 {reset_count} 个标志")
                except Exception as e:
                    print(f"重置统计标志失败: {e}")
                
                # 重置机器学习方法标志为0 - 使用INSERT语句重置所有标志
                try:
                    # 获取所有原始数据的时间戳
                    timestamp_sql = f"SELECT value FROM {device_path}"
                    timestamp_result = session.execute_query_statement(timestamp_sql)
                    
                    reset_count = 0
                    while timestamp_result.has_next():
                        record = timestamp_result.next()
                        timestamp = record.get_timestamp()
                        # 使用INSERT语句将标志重置为0
                        reset_sql = f"INSERT INTO {device_path}(timestamp, ML_IsolationForest) VALUES({timestamp}, 0)"
                        try:
                            session.execute_non_query_statement(reset_sql)
                            reset_count += 1
                        except Exception as e:
                            print(f"重置ML标志失败 {timestamp}: {e}")
                    
                    print(f"✓ 机器学习异常标志已重置，共重置 {reset_count} 个标志")
                except Exception as e:
                    print(f"重置ML标志失败: {e}")
            else:
                print("异常标志数据完整，直接进行检测")
                
        except Exception as e:
            print(f"检查异常标志时间序列失败: {e}")
            # 如果检查失败，可能是时间序列不存在，这时候应该已经在数据导入时创建了
            
    except Exception as e:
        print(f"重置异常标志失败: {e}")

def detect_chunks_statistical(device, chunk_size, window_size, z_threshold, overlap_ratio, total_chunks):
    """统计方法分块检测"""
    from api.anomaly_api import update_detection_progress
    
    # 为每个线程创建独立的数据库连接
    thread_session = test_connection()
    if thread_session is None:
        update_detection_progress(statistical_status='统计方法: 数据库连接失败')
        return
    
    try:
        update_detection_progress(statistical_status='开始统计方法检测...')
        device_path = f"root.noise_data.{device}"
        
        detector = HybridAnomalyDetector(window_size=window_size, z_threshold=z_threshold)
        
        for chunk_idx in range(total_chunks):
            offset = chunk_idx * chunk_size
            
            # 获取数据块 - 查询原始数据
            sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {chunk_size} OFFSET {offset}"
            result = thread_session.execute_query_statement(sql)
            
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
                    print(f"统计方法解析数值失败: {e}")
                    continue
            
            if len(values) == 0:
                # 更新进度即使没有数据
                progress = ((chunk_idx + 1) / total_chunks) * 100
                update_detection_progress(statistical_progress=progress, statistical_status=f'统计方法: {chunk_idx + 1}/{total_chunks} (无数据)')
                continue
            
            # 统计方法检测
            anomalies = detector.stat_detector.detect_modified_zscore(values)
            
            # 批量更新异常标志 - 使用INSERT语句覆盖原有值
            if len(anomalies) > 0:
                for anomaly_idx in anomalies:
                    if anomaly_idx < len(timestamps):
                        timestamp = timestamps[anomaly_idx]
                        # 使用INSERT语句覆盖相同时间戳的记录
                        insert_sql = f"INSERT INTO {device_path}(timestamp, Statistical_ZScore) VALUES({timestamp}, 1)"
                        try:
                            thread_session.execute_non_query_statement(insert_sql)
                        except Exception as e:
                            print(f"插入统计异常标志失败: {e}")
            
            # 更新进度
            progress = ((chunk_idx + 1) / total_chunks) * 100
            update_detection_progress(statistical_progress=progress, statistical_status=f'统计方法: {chunk_idx + 1}/{total_chunks}')
            
            print(f"统计方法完成块 {chunk_idx + 1}/{total_chunks}，数据点: {len(values)}，异常点: {len(anomalies)}")
        
        update_detection_progress(statistical_progress=100, statistical_status='统计方法检测完成')
        
    except Exception as e:
        print(f"统计方法检测失败: {e}")
        import traceback
        traceback.print_exc()
        update_detection_progress(statistical_status=f'统计方法失败: {str(e)}')
    finally:
        thread_session.close()

def detect_chunks_ml(device, chunk_size, window_size, contamination, overlap_ratio, total_chunks):
    """机器学习方法分块检测"""
    from api.anomaly_api import update_detection_progress
    
    # 为每个线程创建独立的数据库连接
    thread_session = test_connection()
    if thread_session is None:
        update_detection_progress(ml_status='机器学习: 数据库连接失败')
        return
    
    try:
        update_detection_progress(ml_status='开始机器学习检测...')
        device_path = f"root.noise_data.{device}"
        
        detector = HybridAnomalyDetector(window_size=window_size, contamination=contamination)
        
        for chunk_idx in range(total_chunks):
            offset = chunk_idx * chunk_size
            
            # 获取数据块 - 查询原始数据
            sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {chunk_size} OFFSET {offset}"
            result = thread_session.execute_query_statement(sql)
            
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
                    print(f"机器学习解析数值失败: {e}")
                    continue
            
            if len(values) == 0:
                # 更新进度即使没有数据
                progress = ((chunk_idx + 1) / total_chunks) * 100
                update_detection_progress(ml_progress=progress, ml_status=f'机器学习: {chunk_idx + 1}/{total_chunks} (无数据)')
                continue
            
            # 机器学习方法检测
            anomalies = detector.ml_detector.detect_isolation_forest(values)
            
            # 批量更新异常标志 - 使用INSERT语句覆盖原有值
            if len(anomalies) > 0:
                for anomaly_idx in anomalies:
                    if anomaly_idx < len(timestamps):
                        timestamp = timestamps[anomaly_idx]
                        # 使用INSERT语句覆盖相同时间戳的记录
                        insert_sql = f"INSERT INTO {device_path}(timestamp, ML_IsolationForest) VALUES({timestamp}, 1)"
                        try:
                            thread_session.execute_non_query_statement(insert_sql)
                        except Exception as e:
                            print(f"插入ML异常标志失败: {e}")
            
            # 更新进度
            progress = ((chunk_idx + 1) / total_chunks) * 100
            update_detection_progress(ml_progress=progress, ml_status=f'机器学习: {chunk_idx + 1}/{total_chunks}')
            
            print(f"机器学习完成块 {chunk_idx + 1}/{total_chunks}，数据点: {len(values)}，异常点: {len(anomalies)}")
        
        update_detection_progress(ml_progress=100, ml_status='机器学习检测完成')
        
    except Exception as e:
        print(f"机器学习检测失败: {e}")
        import traceback
        traceback.print_exc()
        update_detection_progress(ml_status=f'机器学习失败: {str(e)}')
    finally:
        thread_session.close()
