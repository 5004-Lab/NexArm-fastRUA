<script setup>
import { computed, defineAsyncComponent } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import ConceptImage from './ConceptImage.vue'
import { sections } from './methodBank.js'
const LibraryAudit = defineAsyncComponent(() => import('./LibraryAudit.vue'))
const props = defineProps({ id: String, number: String, steps: Array })
const m = String.raw
const methods = {
  perception: [
    '相同的往复动作在不同视角下具有不同幅度，电弧亮斑的移动也不一定随枪尖同步。为保留判别依据，本文先在示范内部确定可见的交互区域，再提取区域内的相对运动，最后由局部几何和讲解共同确定手法。',
    [
      '以候选区间为单位均匀观察八帧。视觉语言模型选择能体现连续动作的子区间及交互点。若局部信息不足，则复看选定区域。原片时间保留到秒，防止把口述中提到的其他手法误归到当前片段。',
      m`t_k=a+(b-a)k/7,\quad k=0,\ldots,7,\qquad D_i=\{d:t_d^s<b_i,\ t_d^e>a_i\}`,
    ],
    [
      '在选定区间取 64 个观测位置。以首帧交互点为基准，在稠密光流场上双线性读取位移。按图像宽高分别归一化坐标。使用相同起点可以减少逐帧累加漂移，但无法消除遮挡造成的错配。',
      m`p_k=p_0+\mathcal B(F_{0k},p_0)\oslash(W-1,H-1),\quad k=0,\ldots,63`,
    ],
    [
      '依据局部帧、稀疏运动点及相交语句形成手法判别。逐帧位移除以图像对角线长度，再除以相邻帧时间差得到速率。沿轨迹的第二主轴投影，以四分位距描述横向幅度，以平滑后横向速度的换向次数除以两倍片段时长估计往复频率。驻留比例为速率低于阈值的区间占比，阈值取中位速率的 0.48 倍和每秒 0.0001 个图像对角线长度中的较大者。类别包含直线形、锯齿形、月牙形、三角运条，另保留非目标类别。预测标签与专家真值分开记录。',
      m`\hat y_i=\mathcal R_\phi(I_i,P_i^{\mathrm{sub}},D_i,\hat y_i^{(0)})`,
    ],
  ],
  discovery: [
    '动作名称难以区分同一手法在不同工件上的局部调节。本文以片段为索引，将姿态、几何和过程相位归入情境描述，再用概率状态描述运动的时间结构，使每条经验能够追溯到可见的轨迹变化。',
    [
      '从判别记录和讲解中归纳情境 c、工艺边界 b、动作 a 及意图 g。姿态与几何均为画面解释。场景中的力、温度和弧长没有独立测量，因而不赋予这些解释物理真值。',
      m`(c_i,b_i,a_i,g_i)=\mathcal C_\phi(\hat y_i,D_i,P_i),\quad c_i=(c_i^p,c_i^s,c_i^t)`,
    ],
    [
      '对 63 个位移区间计算速率、切向单位向量和转角。四状态对角高斯隐马尔可夫模型仅在训练示范上拟合。用后验概率 γ 加权累积状态驻留时间和行程，以相邻状态联合后验估计转移次数 N。',
      m`\tau_j=\sum_t\gamma_{tj}\Delta t_t,\quad \ell_j=\sum_t\gamma_{tj}v_t\Delta t_t,\quad N_{jk}=\sum_t\xi_t(j,k)`,
    ],
    [
      '以片段为证据节点，用有向边连接手法、情境、边界、动作和意图。每个片段单独保存运动组成及转移属性。图谱可按片段查询。训练图只聚合训练分区，验证路径仅供事后分析。',
      m`G_\mathrm{tr}=\bigcup_{i\in\mathcal I_\mathrm{tr}} G_i,\quad G_i=(V_i,E_i,\{\tau_j,\ell_j,N_{jk}\})`,
    ],
  ],
  generation: [
    '语言描述能够概括示范情境，逐点坐标则保留了操作节律。为了使两者在预测中同时起作用，本文将关系路径映射到基座的隐藏空间，并把后续运动分解为局部趋势、平滑形状和逐点修正。',
    [
      '每个基元保留驻留占比、归一化行程及四项转移质量。四组特征串联得到 24 维向量。将其投影到对应语义路径的隐藏位置。训练时去除目标窗自身路径，验证时只读冻结的训练路径。',
      m`z_i=\mathop{\Vert}_{j=1}^{4}\left[\tau_j/T,\ell_j,N_{j1}/N,\ldots,N_{j4}/N\right],\quad N=\sum_{jk}N_{jk}`,
    ],
    [
      '以 Fast-RUA-4B-SFT 为基座，在索引 27 的语言层前注入路径向量、历史点及未来相位查询。以单窗为批次，用 AdamW 联合更新 LoRA 和动作头。前者初始学习率为 0.00011，后者为 0.00032。位置损失拟合轨迹，增量损失惩罚局部跳变。',
      m`\mathcal L=\operatorname{MSE}(\hat Y,Y)+0.15\,\operatorname{SmoothL1}_{0.05}(\Delta\hat Y,\Delta Y)`,
    ],
    [
      '以观测末点为起点，对前 32 点估计线性趋势。衰减速度项限制远期外推，固定首控制点为零的三次 B 样条刻画整体形状，逐点残差恢复细节。输出仍在图像平面，三维工件映射独立于模型评价。',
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
    </template>
  </article>
</template>
