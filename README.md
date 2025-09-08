# 基于IoTDB的数据异常检测和清洗系统

一个基于Flask和IoTDB的时间序列数据清洗系统，提供数据导入、可视化、异常检测和数据清洗功能。

## 目录
[TOC]

## 部署
- 环境准备
  ```
  conda create --name <环境名称> --file requirements.txt
  ```

- IoTDB配置使用默认配置，其余配置和默认值参看`config/settings.py`
  - 端口：6667
  - 用户名：root
  - 密码：root

- 运行
  ```bash
  python app.py  
  ```

- 访问`localhost:5000`即可

## 架构设计
### 数据结构
导入的csv为参杂噪声的时间序列数据，在IoTDB当中存放于路径`root.noise_data.{sensor_name}`下，为每个传感器的时间序列创建如下属性值：

```
value：存放原始数据，float32
Statistical_ZScore:统计方法的标志位，int32，0表示正常，1表示异常，初始化为0
ML_IsolationForest:机器学习方法的标志位,int32，0表示正常，1表示异常，初始化为0
cleaned_value：存放清洗完成的数据，float32，在清洗完成后再创建和插入
```

### 内存优化设计
- 数据导入部分采用并行分批次导入，限制批次大小不超过10000,worker数量不超过16
- 在数据可视化的部分采用分块显示，显示多少就从IoTDB读取多少
- 在异常检测部分采用分批次检测
- 在数据清洗部分采用分批次清洗

### 前后端架构
- 前端：HTML + Bootstrap + chart.js + JS
- 后端：Flask + python

- `app.py`：Flask应用，定义路由，直接调用api层
- `templates/`：前端页面
- `api/`：接口层，主要是调用其他组件和获取进度
  - `import_api.py`：文件上传/导入触发与进度查询
  - `device_api.py`：可视化数据接口
  - `anomaly_api.py`：异常检测接口
  - `cleaning_api.py`：数据清洗接口
  - `detection_engine.py`、`cleaning_engine.py`：两个引擎，分别负责异常检测和数据清洗
- `core/`：核心组件，主要要是异常检测和清洗的算法实现
- `database/`：IoTDB数据库操作封装
- `utils/`：负责类型转换，numpy和IoTDB的原生类型不支持json序列化，得转换一下


## 功能集合
### csv数据导入
- 支持并发分批的数据导入，默认csv第一行包含时间戳date以及各种需要分析的device名称
- 导入时可选择清除原先数据
  - <mark><注意！>：清除数据会删除整个存储组`root.noise_data`</mark>

### 数据可视化
- 支持选择多种设备进行数据可视化
- 采用滑动窗口的形式，支持选择窗口大小和滑动条，节约内存

### 异常检测
- 数据特征分析：通过分析如下特征来给出经验性参数（默认抽前2000个）
  - 变异系数 `cv = std/mean`
    - `cv < 0.1`，数据属于稳定型，推荐组合`window = min(200, n/4)，contamination = 0.05，z = 2.5`
    - `cv > 0.5`，数据属于波动型，`window = min(50, n/8)，contamination = 0.15，z = 3.5`
  - 趋势 `trend`
    - 一阶线性拟合斜率 `np.polyfit(x, values, 1)[0]`
    - `|trend| > 0.1`，属于趋势型，`window = min(100, n/6)，contamination = 0.08，z = 3.0`
  - 周期性 `periodicity`
    - 对零均值序列做自相关，标准化后找峰值（阈值 > 0.3 且为局部极大），找到的第一个峰的滞后作为 `main_period`
    - 如果存在周期（`main_period < len/4`，则认为数据具有周期性），`window = min(main_period*3, n/4)，contamination = 0.1，z = 3.0`
  - 否则认为数据为正常型，`window = min(100, n/5)，contamination = 0.1，z = 3.0`

- 异常检测：
  - 采用统计方法（标准差法）以及机器学习方法（孤立森林）
  - 统计方法——标准差法
    - 计算标准差，与均值的距离超过预设阈值的点被认为是异常点，可调的超参数我给了Z阈值
  - 机器学习方法——孤立森林
    - 是scikit-learn库当中的实现，只需要给超参数即可，这里可调的超参数我只给了异常比例
    - 特征工程
      - 原始值
      - 滑动窗口均值，这里我设为5
      - 一阶差分
      - 与均值的偏差
      - 标准化
  - 两种方法采用并行的方式来执行，都采用滑动窗口的形式来检测

### 数据清洗
- 依旧按照分块的形式来清洗数据
- 识别异常类别
  - 点异常（异常片段 <= 3）
    - 多项式插值，多项式阶数可指定
  - 段异常（异常片段 > 3）
    - 使用邻域窗口的均值来填充，窗口大小可指定