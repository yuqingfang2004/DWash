import numpy as np
from iotdb.utils.IoTDBConstants import TSDataType

def convert_to_json_serializable(obj):
    """将NumPy类型和IoTDB类型转换为JSON可序列化的Python原生类型"""
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, tuple):
        return tuple(convert_to_json_serializable(item) for item in obj)
    elif isinstance(obj, set):
        return list(convert_to_json_serializable(list(obj)))
    elif hasattr(obj, 'item'):  # numpy scalar types
        return obj.item()
    elif hasattr(obj, 'tolist'):  # numpy arrays
        return obj.tolist()
    else:
        return obj

def parse_device_value(value_field):
    """解析设备数据值，确保返回Python原生类型"""
    if hasattr(value_field, 'get_data_type'):
        data_type = value_field.get_data_type()
        if data_type == TSDataType.FLOAT:
            return float(value_field.get_float_value())
        elif data_type == TSDataType.DOUBLE:
            return float(value_field.get_double_value())
        elif data_type == TSDataType.INT32:
            return float(value_field.get_int_value())
        elif data_type == TSDataType.INT64:
            return float(value_field.get_long_value())
        else:
            try:
                obj_value = value_field.get_object_value()
                return float(str(obj_value))
            except:
                print(f"无法解析数据类型 {data_type} 的值")
                raise ValueError(f"无法解析数据类型 {data_type}")
    else:
        # 如果没有数据类型信息，尝试常见的获取方法
        try:
            return float(value_field.get_double_value())
        except:
            try:
                return float(value_field.get_float_value())
            except:
                try:
                    return float(value_field.get_int_value())
                except:
                    try:
                        return float(value_field.get_long_value())
                    except:
                        print(f"无法解析字段值")
                        raise ValueError("无法解析字段值")
