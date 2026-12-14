<script setup>
import { computed, defineAsyncComponent } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import ConceptImage from './ConceptImage.vue'
import { sections } from './methodBank.js'
const LibraryAudit = defineAsyncComponent(() => import('./LibraryAudit.vue'))
const props = defineProps({ id: String, number: String, steps: Array })
const m = String.raw
const rotationFormula = m`\Delta\phi_i=\operatorname{wrap}(\phi_q-\phi_i),\quad r(t)=\sum_{i=1}^3 w_i c_i A_i^{*}\big[\cos(2\pi f_q t+\phi_i+\Delta\phi_i)-\cos(\phi_i+\Delta\phi_i)\big]`
const gateFormula = String.raw`w=\frac{\max(0,\langle U,V\rangle_F)}{\|U\|_F^2+\|V\|_F^2},\qquad \widehat Y=p_{32}+(1-w)U+wV`
const methods = {
  perception: [
    '一段讲解可能涉及多次操作，单帧图像也难以区分推进和折返。本文以工具和工件的可见交互点为共同参照，将时间区间、位移轨迹和讲解归入同一示范事件，输出具有时间边界的操作模式。',
    [
      '以候选区间为单位均匀观察八帧。视觉语言模型选择能体现连续动作的子区间及交互点。若局部信息不足，则复看选定区域。原片时间保留到秒，防止把口述中提到的其他操作模式误归到当前片段。',
      m`t_k=a+(b-a)k/7,\quad k=0,\ldots,7,\qquad D_i=\{d:t_d^s<b_i,\ t_d^e>a_i\}`,
    ],
    [
      '在选定区间取 64 个观测位置。以首帧交互点为基准，在稠密光流场上双线性读取位移。按图像宽高分别归一化坐标。使用相同起点可以减少逐帧累加漂移，但无法消除遮挡造成的错配。',
      m`p_k=p_0+\mathcal B(F_{0k},p_0)\oslash(W-1,H-1),\quad k=0,\ldots,63`,
    ],
    [
      '依据局部帧、稀疏运动点及相交语句形成操作模式判别。逐帧位移除以图像对角线长度，再除以相邻帧时间差得到速率。沿轨迹的第二主轴投影，以四分位距描述横向幅度，以平滑后横向速度的换向次数除以两倍片段时长估计往复频率。驻留比例为速率低于阈值的区间占比，阈值取中位速率的 0.48 倍和每秒 0.0001 个图像对角线长度中的较大者。将运动特征与画面证据一并保存。分类标签属于模型判别，尚无逐段专家标注。',
      m`\hat y_i=\mathcal R_\phi(I_i,P_i^{\mathrm{sub}},D_i,\hat y_i^{(0)})`,
    ],
  ],
  discovery: [
    '操作类别相同的两段示范可能在换向时机和边界驻留上存在差异。本文以片段为索引，将姿态、几何和过程相位归入情境描述，再用概率状态描述运动的时间结构，使每条经验能够追溯到可见的轨迹变化。',
    [
      '从判别记录和讲解中归纳情境 c、操作边界 b、动作 a 及意图 g。姿态与几何均为画面解释。场景中的力、温度和空间距离没有独立测量，因而不赋予这些解释物理真值。',
      m`(c_i,b_i,a_i,g_i)=\mathcal C_\phi(\hat y_i,D_i,P_i),\quad c_i=(c_i^p,c_i^s,c_i^t)`,
    ],
    [
      '对 63 个位移区间计算速率、切向单位向量和转角。四状态对角高斯隐马尔可夫模型仅在训练示范上拟合。用后验概率 γ 加权累积状态驻留时间和行程，以相邻状态联合后验估计转移次数 N。',
      m`\tau_j=\sum_t\gamma_{tj}\Delta t_t,\quad \ell_j=\sum_t\gamma_{tj}v_t\Delta t_t,\quad N_{jk}=\sum_t\xi_t(j,k)`,
    ],
    [
      '以片段为证据节点，用有向边连接操作模式、情境、边界、动作和意图。每个片段单独保存运动组成及转移属性。图谱可按片段查询。训练图只聚合训练分区，验证路径仅供事后分析。',
      m`G_\mathrm{tr}=\bigcup_{i\in\mathcal I_\mathrm{tr}} G_i,\quad G_i=(V_i,E_i,\{\tau_j,\ell_j,N_{jk}\})`,
    ],
  ],
  generation: [
    '由观测前缀检索训练图谱，先估计下一个时间段可能处于何种运动状态，再按所预测的停留占比和速度生成 32 步连续动作。检索、阶段预测和位移解码只使用当前窗口的前 32 点、前缀图像及训练库。',
    [
      '在训练图谱中召回三个不同来源的示范。每条路径的四态时序边记录转移次数 N。用训练集的全局转移概率 A 平滑后逐行归一，从观测末点后验 π 出发推进 k 步。将此分布、示范四态后验、三类阶段指示和相对速度合为每步 12 维输入。训练时排除同一原片。',
      m`P_i=\operatorname{RowNorm}(N_i+A),\quad g_k=\sum_{i=1}^{3} w_i[\pi P_i^k,\gamma_{ik},e_{ik},\log(1+v_{ik}/v_{i0})]`,
    ],
    [
      '以 Fast-RUA-4B-SFT 的多模态特征为输入。路径向量、历史轨迹和并行查询传入末层，在查询和取值投影上施加秩 8 适配。阶段预测器估计推进、换向、停留的概率和整窗低速时间占比。联合监督调速前后的轨迹、阶段分类、停留占比、相对速度及输出轨迹的软低速占比。',
      m`\mathcal L= L_{traj}+0.35L_{raw}+0.36L_{CE}+1.8L_{time}+0.35L_{speed}+0.55L_{slow}`,
    ],
    [
      '按预测低速占比确定步数 K，以停留相对得分和基础步速选出相应时段。移动时由推进和换向概率混合两种步速，保留部分原解码速度。以观测速度和采样周期确定步长尺度，沿基础轨迹方向积分。是否真正停留由生成位置独立测量。',
      m`K=\operatorname{round}(32\hat\rho),\qquad \hat p_{32+k}=p_{32}+u\sum_{j=1}^k\hat s_j\hat d_j`,
    ],
  ],
}
const content = computed(() => methods[props.id])
const math = (t) => katex.renderToString(t, { displayMode: true, trust: false })
const schema = [
  ['视频片段', 'id, video, sha256, start, end', '追溯原片并隔离数据来源'],
  ['时标文稿', 'document, quote', '保留原声、字幕、起止时间及被引用的语句'],
  ['运动观测', 'times, xy [64 × 2]', '按同一序号保存时间和归一化图像坐标'],
  [
    '动作特征',
    'speed, lateral_amp, osc_freq_hz, dwell_ratio',
    '描述推进速率、横向摆幅、往复摆频和驻留占比',
  ],
  ['情境证据', 'decision, concept, motion', '关联推断标签、语义路径和四态运动统计'],
  ['预测样本', 'I₁₆, X [32 × 2], Y [32 × 2]', '图像及前缀作为观测，后段只作监督或评价'],
]
</script>
<template>
  <article class="prose">
    <template v-if="id === 'dataset'">
      <p><a href="#results/corpus">教学原片的独立划分</a>覆盖教学目录中的 1,257 部原片。原片先按摘要分组，重复画面指纹用于筛查相近版本。每部原片最多保留三个不同窗口。训练图谱、验证集和独立测试集使用互不相交的原片。此前参与过模型开发的原片不进入新评估集。</p>
      <LibraryAudit />
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 6　单条操作示范的字段
          </caption>
          <thead>
            <tr>
              <th>样本组成</th>
              <th>数据字段</th>
              <th>用途</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in schema">
              <td v-for="x in row">{{ x }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        将一窗重采样为 64 点后，以第 32
        点为界。动作头读取相对观测末点的坐标和相位，图分支读取训练路径。两支在隐藏层融合，逐窗打乱训练。模型选择及误差计算均保留来源编号，避免把同一段录像的邻近帧分配到不同集合。
      </p>
      <a href="#dataset/analysis">浏览样本明细</a>
    </template>
    <template v-else-if="content">
      <p>{{ content[0] }}</p>
      <ConceptImage :topic="id" />
      <section v-for="([key], i) in steps" :key="key">
        <h2>
          <a :href="'#' + key">{{ number }}.{{ i + 1 }}　{{ sections[key][0] }}</a>
        </h2>
        <p>{{ content[i + 1][0] }}</p>
        <div class="equation">
          <div class="math" v-html="math(content[i + 1][1])"></div>
          <span>({{ Number(number.slice(-1)) * 3 - 2 + i }})</span>
        </div>
      </section>
      <p v-if="id === 'discovery'">在<a href="#results/corpus">教学视频实验</a>中，节律标签取决于横向极值的显著性和稳定性。至少检测到四个有效极值，再检查同相极值间隔的变异系数、主频附近的能量占比及周期估计的一致性。满足周期要求后，才以 0.65 Hz 区分高低频。持续低速段和直进程度用于区分间歇停留、连续推进及非周期调节。每条关系保留其训练窗口编号。</p>
      <template v-if="id === 'generation'">
        <p><a href="#results/context">情境驱动的经验选择</a>以图像特征和最近 16 个位置描述当前情境。每段示范对应一个历史状态及其后续位移。先按运动、状态、画面距离选出 24 个异源候选，再将候选方向和尺度对齐，按预测时域估计经验权重。对已经结束的首步预测计算位移增益，避免继续放大不可靠的调整。</p>
        <p><a href="#results/intent">意图引导的空间推进预测</a>把接下来的运动分成四点一段。预测器先估计推进方向和阶段，用候选的方向余弦及阶段概率重排经验，再将局部位移转回图像平面。片内检索从过去 32 个点寻找相似的四步动作，补偿近期的位移偏差。解码器在换向段调整位移方向，在停留段减小中间两步的速度。整段预测不接收新位置，分段预测每四点更新起点及历史。</p>
        <p><a href="#results/stage">动作阶段预测实验</a>将四个隐状态作为输入，将三类可观测动作作为监督。速度不超过前缀速度中位数的 48% 时标记为停留，速度界值下限为 0.0001 D/s。其余步中，相邻位移方向改变超过 60° 记为换向，其他记为推进。D 为画面对角线。标签反映二维运动，不能直接推断操作意图。</p>
        <h3>观测相位驱动的动作合成</h3>
        <p>以观测末点为时间零点，联合拟合线性漂移及正余弦分量。当前轨迹的前 32 点给出主频 f<sub>q</sub> 和相位 φ<sub>q</sub>。从训练图谱中检索三段示范，分别估计其主相位 φ<sub>i</sub>，将方向不同的横向摆动旋转到同一衔接相位。</p>
        <div class="equation"><div class="math" v-html="math(rotationFormula)"></div></div>
        <p>检索权重 w<sub>i</sub> 表示操作状态的相似度。周期权重 c<sub>i</sub> 由双方的拟合质量、振幅及频率差决定。示范振幅 A<sub>i</sub><sup>*</sup> 限定为当前振幅的 0.45 至 1.65 倍。减去零时刻的值使衔接位移为零。周期依据不足时，相应示范的横向贡献为零。</p>
        <p>将合成参考送入逐点门控解码器，平滑去趋势的横移分量，并对摆幅低估和节律偏差增加损失。<a href="#results/phase">相位消融</a>另行训练旋转角固定为零的模型，保留频率匹配和幅值处理。</p>
        <h3>状态检索基线</h3>
        <p>在<a href="#results/corpus">跨原片实验</a>中，先从观测前缀提取速度、幅频、驻留和运动基元分布，再用邻域内的关系重合度及转移相似性重排候选。取三个不同训练来源中的局部动作作为解码参考。打乱组保留检索键，将对应的关系、转移统计和动作参考整体交换到不同原片。通过横向四分位距损失和逐步位移损失，分别监督摆幅和动作变化。</p>
        <p>
          在<a href="#results/retrieval">状态检索实验</a>中，模型根据前 32 个观测点估计局部运动方向、速度和状态转移分布，排除同源示范，按相似度和图邻域支持度选出三条经验路径。
          将路径关系编码为三个条件向量，连同当前运动状态送入多模态模型的末层。解码器对未来 32 个采样点逐点学习经验权重。
          节律检索版本使用示范的频谱幅值和当前观测的相位生成动作参考，避免直接照搬另一段示范的起始相位。
        </p>
        <p>
          方向校正分支从多个时间尺度的观测均值中减去观测末点，得到局部位移。横纵轴共享系数，不设截距。每个训练窗取
          17 个连续切点，用前 16 点预测后 32
          点。通过迭代重加权回归减小异常位移的影响，以二阶差分平滑预测系数。单切点方案单独评估。
        </p>
        <p>
          同类语义邻居的重合度和状态转移分布的相似度决定训练图边权。图正则惩罚相邻示范在局部方向上的预测残差差异，系数允许为零。设局部分支和原策略相对观测末点的预测位移分别为
          U 和 V。按两者的内积计算主干权重，方向冲突时仅采用局部预测。
        </p>
        <div class="equation">
          <div class="math" v-html="math(gateFormula)"></div>
        </div>
        <p>
          两段位移均为零时取权重零。<a href="#results/direction">方向校正消融</a
          >报告相同验证窗上有图和无图的预测表现。
        </p>
      </template>
    </template>
  </article>
</template>
