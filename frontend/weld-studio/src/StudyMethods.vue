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
    'Fast-RUA 将空间量的测量交给感知工具。沿用这一思路，本文在模型外计算轨迹和基元统计，将经验路径投影到 Fast-RUA 的隐藏空间。策略用一次前向计算预测整段轨迹，分别估计运动趋势、样条形状和局部残差。',
    [
      '每个基元保留驻留占比、归一化行程及四项转移质量。四组特征串联得到 24 维向量。将其投影到对应语义路径的隐藏位置。训练时去除目标窗自身路径，验证时只读冻结的训练路径。',
      m`z_i=\mathop{\Vert}_{j=1}^{4}\left[\tau_j/T,\ell_j,N_{j1}/N,\ldots,N_{j4}/N\right],\quad N=\sum_{jk}N_{jk}`,
    ],
    [
      '以 Fast-RUA-4B-SFT 为基座，在索引 27 的语言层前注入路径向量、历史点及未来相位查询。以单窗为批次，用 AdamW 联合更新 LoRA 和动作头。前者初始学习率为 0.00011，后者为 0.00032。位置损失拟合轨迹，增量损失惩罚局部跳变。',
      m`\mathcal L=\operatorname{MSE}(\hat Y,Y)+0.15\,\operatorname{SmoothL1}_{0.05}(\Delta\hat Y,\Delta Y)`,
    ],
    [
      '以观测末点为起点，对前 32 点估计线性趋势。衰减速度项限制远期外推，固定首控制点为零的三次 B 样条刻画整体形状，逐点残差恢复细节。以该输出作为冻结主干预测，另行考察方向校正。',
      m`\hat p_{32+k}=p_{32}+0.32\,ke^{-0.08k}\hat v+\sum_{j=0}^{11}B_{j,3}(k)C_j+0.22\,r_k`,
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
