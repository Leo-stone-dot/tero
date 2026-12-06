# tero 下一阶段演进计划：自适应 Leaf-Frame JIT 与场景驱动自主迭代体系

> **硬约束（永远不可妥协）**：
> 1. **100% 标准 Thrift Binary 线协议**：零协议改动，保障 Mesh / 旁路抓包 / 审计 / 流量回放完全兼容。
> 2. **Go 版本无关 & 零 `//go:linkname`**：延续 Leaf-Frame JIT 六大不变量（I1–I6），原生通过 `-race` 与 `-gcflags=all=-d=checkptr=2`，覆盖 Go 1.20–1.27+（AMD64 & ARM64）。
> 3. **代码是负债，不是资产**：每项演进必须由真实场景 Profile 驱动，经 AB-BA 护栏验证有显著收益才晋升，拒绝无数据支撑的复杂性。

---

## 一、两条演进路线总览

| 维度 | 路线 A：框架内全套四层自适应 JIT | 路线 B：场景特化 API + 场景驱动自主迭代体系 |
|---|---|---|
| **API 变更** | **0 变更**（兼容 `EncodedSize` / `EncodeObject` / `DecodeObject`） | 新增场景特化 API（如 `DecodeProjected` / `AppendObject`） |
| **目标场景** | 所有存量全量编解码业务（零改造成本） | 网关 / 路由 / BFF / 风控 / 特征过滤 / 推荐大包等极端场景 |
| **核心杠杆** | 运行时 PGO 流量画像（AOT 静态编译永远做不到） | **按需投影解码（跳过 95% 无关字段）+ 场景级自动迭代闭环** |
| **物理可达收益** | 冷启动 **10×–100×**；稀疏大结构体 **2×–4×**；全量稳态再提 **15%–40%** | 大包局部字段读取 **100×–1000×**（200 µs → ~50–200 ns，0 分配） |

---

## 二、路线 A：框架内四层自适应 Leaf-Frame JIT（Drop-In 极致性能）

### A1. 冷热分层与异步编译（Tier-0 → Tier-1）
- **机制**：结构体前 `N` 次调用（如 `< 64`）走轻量采样路径（0 JIT 编译延迟、0 码区内存）；达到热度阈值后，后台 goroutine 编译 Tier-1 并原子替换 `encProg`/`decProg`。
- **收益**：解决多 IDL 服务冷启动毛刺与冷类型码区内存占用。

### A2. 线上流量画像驱动的 PGO 重编译（Profile-Guided Specialization）
- **采样内容**（仅在 Tier-0 采样窗口内低开销记录，晋升 Tier-1 后零采样税）：
  1. **真实 wire 字段出现序列** → 生成按线上实际顺序排列的 `dExpectHdr` 推测直落链（无视静态 field ID 顺序，跳过常年为 nil 的 optional 字段）。
  2. **高频非空 `*SubStruct` 掩码** → `reflect.StructOf` Struct-Graph Arena **仅打包线上高频非空的子结构体**，杜绝稀疏结构体内存浪费。
  3. **热/冷字段分离** → 热字段内联直线排布，冷字段与异常分支外置，压缩热路径 I-cache 占用。

### A3. 按类型自适应 Slab（Adaptive Slab Sizing）
- **机制**：每个 `decProg` 维护解码字节数与字符串槽位数的滑动均值（EMA），直接按该接口真实尺寸分配 `noscanSlab` / `strSlab`。
- **收益**：消除 `pprof` 中占比 23.6% 的 `memclrNoHeapPointers` 浪费与大包反复 `ExitFlushSlab`。

### A4. 硬件微内核自适应（Adaptive Micro-Kernels）
- 在现有 SSSE3 `PSHUFB` / ARM64 NEON / ERMS `REP MOVSB` 基础上，按启动 CPUID（如 AVX2 256-bit `VPSHUFB`）与字段历史平均长度自动选择最优拷贝/翻转指令序列。

---

## 三、路线 B：场景特化 API 与“场景驱动自主迭代”体系（100×–1000× 突破）

路线 B 的核心不只是多写几个 API，而是**把“人肉看业务写特化代码”升级为“针对任意真实业务场景自动发现、自动生成、自动验证、自动晋升”的闭环系统**。

### B1. 核心场景特化能力（第一批高价值原语）
1. **零拷贝按需投影解码（`DecodeProjected` / Field-Mask Projection）**：
   - 面向 50 KB–400 KB 大包但当前服务只读 2–5 个字段的场景（网关、路由、鉴权、风控、特征过滤）。
   - JIT 根据 `FieldMask` 编译极简状态机：目标字段直接零拷贝提取，其余 95% 字段在寄存器内原地高速 `skip`（**0 堆分配、0 map/slice 构建**），实现 **100×–1000×** 延迟下降。
2. **单趟编码（`AppendObject` + EMA 容量预测）**：
   - 彻底省掉 `EncodedSize` 第一遍整树遍历，按类型历史 EMA 长度一次性预分配输出 buffer，单趟直出标准 Thrift Binary 字节流（额外省 15%–25% CPU）。
3. **热字段原位改写（Wire-Level Patch / Re-route）**：
   - 代理/网关只需改写大包中 1–2 个标量字段（如 `TraceID`/`RouteTag`/`Timestamp`）并透传其余字节时，直接定位偏移原位修改，免去全量反序列化 + 重新序列化。

### B2. 场景驱动的自主迭代闭环（Scenario-Driven Autonomous Loop）

```mermaid
flowchart LR
    S["1. 场景采集<br/>(真实 IDL + 脱敏流量/访问掩码)"] --> P["2. 自动画像与诊断<br/>(Agent 1: pprof + 稀疏度 + 热点分布)"]
    P --> D["3. 策略合成与实现<br/>(Agent 2: 投影/PGO/SIMD/Arena 特化)"]
    D --> M["4. 黑盒契约与护栏<br/>(Agent 3: 场景指标 + 零回退护栏)"]
    M --> V["5. 双架构独立验收<br/>(Agent 4: AMD64 Xeon + ARM64 M2<br/>AB-BA + checkptr=2 + -race + 协议等价)"]
    V -- "REJECT (退化/破护栏)" --> P
    V -- "ACCEPT (全部达标)" --> R["6. 晋升主仓 / PR 交付"]
```

- **场景插件化输入**：任何业务只需提供 `IDL + 脱敏样本包（+ 可选字段访问清单）`，即可接入同一套自主迭代流水线。
- **双架构真机验收**：同时在 `devbox`（Linux AMD64 Intel Xeon，Go 1.21–1.27 多版本）与 Apple Silicon（ARM64）跑 AB-BA 统计显著性检验。
- **铁律护栏**：
  - 协议 100% 四向等价（JIT == Reflect == AOT KitexFast == Apache Thrift）
  - 0 `//go:linkname`、`-race` 与 `-gcflags=all=-d=checkptr=2` 全绿
  - 冷编译时间、JIT 码区内存、小对象延迟零回退

---

## 四、分阶段落地里程碑

| 阶段 | 目标 | 验收标准（Exit Criteria） |
|---|---|---|
| **Phase 1（路线 B 破冰）** | 落地 `DecodeProjected`（按需投影解码）+ 基准套件 | 17.5 KB / 443 KB 大包提取 2–3 个字段达到 **100×–1000×** 提速、**0 allocs/op**、双架构 `checkptr=2` 通过 |
| **Phase 2（自主迭代脚手架）** | 固化场景驱动 4-Agent 自主迭代流水线（支持一键接入新场景 IDL/流量在 `devbox` + 本机跑 AB-BA） | 任意新场景 1 条命令完成画像 → 候选优化 → 双架构 AB-BA 裁决报告 |
| **Phase 3（路线 A 核心）** | 落地按类型自适应 Slab（EMA）+ 采样 PGO Tier-1 重编译（`dExpectHdr` 真实顺序 + 精准 Arena） | 稀疏生产结构体（`service_rpc_idl`）Unmarshal 再降 **25%–50%**，冷启动编译开销降 **10×+** |
| **Phase 4（单趟编码）** | 落地 `AppendObject` 单趟编码 + AVX2 `VPSHUFB` 自适应 | 端到端 Marshal CPU 再降 **15%–25%**，全维度打平或反超 AOT |
