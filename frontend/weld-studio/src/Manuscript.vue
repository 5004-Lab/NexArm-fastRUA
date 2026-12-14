<script setup>
import { ref, shallowRef, onMounted, onUnmounted } from 'vue'
import { request, fmt } from './research.js'
import { compare, avg } from './forecast.js'
import { fetchHead, diagnose } from './direction.js'
import { sections, paperTitle } from './methodBank.js'
import ConceptImage from './ConceptImage.vue'
const props = defineProps({ topic: String })
const revised = shallowRef()
const d = shallowRef(),
  fault = ref(''),
  ctl = new AbortController()
onMounted(async () => {
  if (!['overview', 'discussion', 'conclusion'].includes(props.topic)) return
  try {
    const get = (q) => request('agent-study', q, null, ctl.signal)
    const s = await get({})
    if (!s?.epoch || s.status !== 'complete') return
    const [g, p] = await Promise.all(
      ['graph', 'predictions'].map((part) => get({ id: s.id, part, epoch: s.epoch })),
    )
    const a = compare(g, p, s)
    if (a)
      d.value = {
        ...a,
        s,
        g,
        p,
        off: a.ablations.find((m) => m.name === '屏蔽全部图信息'),
        control: a.ablations.find((m) => m.name === '无图重训'),
      }
    if (a && s.control?.status === 'complete') {
      const h = await fetchHead(s)
      if (h && !ctl.signal.aborted) revised.value = diagnose(h, a.refs, p)
    }
  } catch (e) {
    if (!ctl.signal.aborted) fault.value = e.message
  }
})
onUnmounted(() => ctl.abort())
function sensitivity(d) {
  const diffs = d.model.omissions.map((a, i) => avg(d.control.omissions[i]) - avg(a))
  if (Math.min(...diffs) < 0 && Math.max(...diffs) > 0)
    return '移除不同原片后，图条件策略的相对收益发生符号反转，方法排序对示范来源敏感。'
  return '逐部移除后，相对收益的方向没有反转。'
}
const route = [
  [
    'perception',
    '教学录像、时标讲解',
    '按事件时窗提取交互点轨迹，结合讲解确定操作模式',
    '带操作标签的轨迹片段',
  ],
  ['discovery', '轨迹片段、局部证据', '解析情境，分解运动基元，连接原片证据', '带时序属性的经验图'],
  [
    'generation',
    '冻结训练图、图像、前缀',
    '注入经验路径属性，并行解码整段轨迹',
    '未来 32 步二维轨迹',
  ],
]
</script>
<template>
  <article class="prose">
    <template v-if="topic === 'overview'">
      <h2 class="paper-title">{{ paperTitle }}</h2>
      <p class="lead">
        <strong>摘要　</strong
        >人类在连续操作中会依据局部情境调节速度、方向和驻留时机。类别标签难以描述这些调节发生的时刻，单独的轨迹又缺少动作发生的条件。为检验历史示范能否改善后续动作生成，本文将工具辅助的空间感知和图谱条件下的动作预测分开建模。首先，利用视觉跟踪工具测量交互点位移，结合时标讲解辨识操作模式。其次，依据运动基元的驻留及转移描述操作节律，将其作为属性写入经验图谱。最后，将训练图谱中的经验路径注入视觉语言策略，一次前向计算并行预测未来
        32 个位置。基于 1,257 部教学原片筛得 564 个窗口，按来源隔离训练集、验证集和独立测试集。在 66 部独立测试原片上，模型赋予同节律示范的权重从打乱组的 23.56% 提高到 37.55%。进一步采用相位对齐、平滑解码和节律监督，在相同留出集上将频率绝对误差从 0.535 降至 0.316 Hz。真实图谱、打乱图谱和无图谱的平均位移误差分别为 0.04186、0.04191 和 0.04235。再以图谱转移概率预测动作阶段，真实图谱组的停留时长误差从 0.536 降至 0.346 s。打乱图谱和无图谱组也分别达到 0.342 和 0.346 s。调速机制减小了停留时长偏差，尚无充分证据表明收益来自正确匹配的图谱。<a href="#results/corpus">初次评估</a>　<a href="#results/phase">相位复验</a>　<a href="#results/stage">阶段预测</a>
      </p>
      <p class="keywords">
        <b>关键词　</b>操作经验　工具增强感知　运动基元　时序图谱　连续动作生成
      </p>
      <section class="paper-intro">
        <h2>1　引言</h2>
        <p>
          在精细制造中，熟练操作者常沿同一路径反复作业，却很少以完全相同的速度通过整段路径。接近边界时的减速、换向前的短暂停留以及离开局部区域后的速度恢复，反映了操作者对当前作业条件的判断。轨迹记录能够回答工具经过了哪些位置，工艺说明能够给出作业要求，但二者都难以单独解释操作者在何处改变动作，以及这种改变在另一段操作中是否仍然适用。如何从人类示范中取得这些局部调整的依据，是机器人学习连续操作技能的一个基本问题<a
            href="https://doi.org/10.1109/JAS.2020.1003518"
            >[1]</a
          ><a href="https://doi.org/10.1016/j.rcim.2025.103027">[2]</a>。
        </p>
        <p>
          本文将操作者在特定情境下为实现局部目标而反复采用的运动调节规律称为<strong>操作经验</strong>。其中，情境说明调整发生的条件，运动节律描述操作者如何调整，二者通过具体示范中的时间区间建立联系。已有研究从运动速度的频域特征中辨识操作者的行为差异<a
            href="https://www.ieee-jas.com/article/doi/10.1109/JAS.2020.1003518"
            >[1]</a
          >。若希望进一步利用这些差异生成动作，还需确定它们在一次操作的哪个阶段出现，以及下一阶段的运动如何随之改变。
        </p>
        <p>
          以图 1
          中的往复操作为例。讲解指向工件一侧的局部区域，交互点的横向位移则记录了多次折返。同一类动作在相邻两个周期内可能具有相近的幅度，却在接近边界时以不同的速率换向。类别相同并不意味着这两段动作可以互换。因此，本文以一次示范事件为单位，同时保留局部画面、讲解和按时间排列的位移观测。
        </p>
        <ConceptImage topic="overview" />
        <p>
          针对操作经验的获取，Zhou 等<a href="https://doi.org/10.1016/j.rcim.2025.103027">[2]</a
          >从专家示范中提取运动及工艺参数，建立可供机器人复用的技能库。此类方法能够将示范参数直接关联到作业条件，但普通教学录像往往缺少同步位姿和过程测量。Wang
          等<a href="https://doi.org/10.1016/j.jmsy.2026.02.001">[3]</a
          >从另一角度研究了隐性经验的表达，通过视觉线索和回顾性报告追溯检验判断的依据。对连续操作而言，即使情境和动作名称相同，运动的持续时间和转移次序仍会不同。如何将这些时序差异保留在经验关系中，直接影响模型能否据此区分后续动作。
        </p>
        <p>
          在机器人操作学习中，Fast-RUA<a href="https://roboterax.github.io/Fast-RUA/#abstract"
            >[4]</a
          >采用专用感知工具承担几何测量，通过简短的推理示范学习调用工具。本文沿用感知计算与策略推断分工的思想，进一步研究如何由示范中已经量化的经验生成连续位置。视觉工具在模型外估计交互点位移，经验图谱提供其他示范中的情境和节律信息，动作预测头据此一次生成多个未来位置。本文对已有监督微调基座开展轨迹监督学习，实验范围不含原项目的在线强化学习。
        </p>
        <p>
          上述问题涉及三个相互衔接的难点。其一，口头讲解和示范动作存在时间偏移，难以确定一句讲解对应哪段运动。其二，同一操作模式内部的节律差异常被类别标签掩盖，难以从中提炼可复用的规律。其三，经验以离散关系表示，动作却随时间连续变化，难以区分预测改善来自历史经验还是当前轨迹本身。为此，本文围绕以下三个方面开展研究。
        </p>
        <ol class="contributions">
          <li>
            <strong>{{ sections.perception[0] }}。</strong
            >以可见交互点为参照，利用时窗内的位移变化确定操作事件，将局部动作对应到原片和同期讲解。
          </li>
          <li>
            <strong>{{ sections.discovery[0] }}。</strong
            >以隐状态分解描述局部动作，将驻留时间、行程及状态转移附着于经验路径，使同一模式下的不同操作节律可以分别表示。
          </li>
          <li>
            <strong>{{ sections.generation[0] }}。</strong
            >将经验路径的数值属性注入相应的语言表示，结合观测图像和历史轨迹生成连续位置。通过推理干预和独立去图重训，分别检验图谱的使用及其预测收益。
          </li>
        </ol>
        <p>
          本文其余部分安排如下。第 2 节回顾操作辨识、经验表征和动作生成的研究进展。第 3
          节给出操作经验的定义及预测问题。第 4 节阐述方法，第 5 节说明数据集构建。第 6
          节报告各组实验，并通过案例分析、消融实验和对比实验检验经验信息的作用。第 7
          节讨论示范来源和观测条件对结论的影响。第 8 节总结全文。
        </p>
        <details class="refs">
          <summary>引言参考文献</summary>
          <ol>
            <li>
              <a href="https://doi.org/10.1109/JAS.2020.1003518"
                >Digital Twin for Human-Robot Interactive Welding and Welder Behavior Analysis</a
              >. IEEE/CAA Journal of Automatica Sinica, 2021.
            </li>
            <li>
              <a href="https://doi.org/10.1016/j.rcim.2025.103027"
                >Teaching robots to weld by leveraging human expertise</a
              >. Robotics and Computer-Integrated Manufacturing, 95, 103027, 2025.
            </li>
            <li>
              <a href="https://doi.org/10.1016/j.jmsy.2026.02.001"
                >Explicating visual tacit knowledge in industrial welding inspection with
                context-aware cognitive pathway graph</a
              >. Journal of Manufacturing Systems, 85, 366–385, 2026.
            </li>
            <li>
              <a href="https://roboterax.github.io/Fast-RUA/#abstract"
                >Fast-RUA: Post-Training a Real-Time Robot-Use Agent</a
              >.
            </li>
          </ol>
        </details>
      </section>
    </template>
    <template v-else-if="topic === 'definition'">
      <h2>3.1　操作经验的内涵</h2>
      <p>
        <b>定义 1　操作经验。</b
        >在给定作业情境下，操作者围绕局部目标调整运动方向、速度和停留时机，并在同类情境中重复呈现的运动规律。一次示范为这一规律提供一个观测实例。重复出现的模式构成候选经验，其可复用性需要由独立示范检验。
      </p>
      <p>
        在教学视频中，操作对象、工件局部形态及讲解提供情境线索。轨迹反映动作在图像平面上的实现，运动基元刻画动作何时发生变化。三者通过时间区间和原片编号相互关联。
      </p>
      <div class="formal">ℰᵢ = (cᵢ, aᵢ, mᵢ, rᵢ)　　mᵢ = {(τₖ, ℓₖ, Nₖ₁, …, Nₖ₄)}ₖ₌₁⁴</div>
      <p>
        其中，cᵢ 表示从场景及讲解归纳出的情境，aᵢ 表示动作描述，mᵢ 为四个运动状态的时间统计，rᵢ
        保存原片、时间戳及可引用语句。操作意图是带来源的解释，不能作为操作者真实心理状态的测量。
      </p>
      <h2>3.2　经验的可检验形式</h2>
      <p>
        设 I 为观测段内的图像，X、Y 分别表示已知和留出的点序列，G
        为训练原片构成的经验图。预测时只允许访问 I、X 和
        G。对同一组留出片段，分别计算模型屏蔽图输入和独立无图重训时的误差变化。
      </p>
      <div class="formal">
        Δ<sub>使用</sub> = L(f<sub>θ</sub>(I,X,∅),Y) − L(f<sub>θ</sub>(I,X,G),Y)<br />Δ<sub
          >收益</sub
        >
        = L(f<sub>φ</sub>(I,X,∅),Y) − L(f<sub>θ</sub>(I,X,G),Y)
      </div>
      <p>
        第一项度量固定参数下模型对图信息的依赖，第二项度量重新训练后图条件方法的相对收益。两者取正分别表示误差下降。即使第一项为正，也不能据此推出第二项为正。
      </p>
    </template>
    <template v-else-if="topic === 'framework'">
      <h2>感知工具驱动的连续动作生成框架</h2>
      <p>
        图 2
        给出从操作示范到连续轨迹的生成过程。离线阶段从时窗提取交互点序列，将时间统计附在带来源的语义关系上。在线阶段只读取冻结的训练图，以当前观测生成连续预测。留出片段的完整轨迹只用于事后评价和案例解释。
      </p>
      <ConceptImage topic="framework" />
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 4　模块间的数据接口
          </caption>
          <thead>
            <tr>
              <th>方法</th>
              <th>输入</th>
              <th>处理方式</th>
              <th>输出</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="[id, x, op, y] in route">
              <th>
                <a :href="'#' + id">{{ sections[id][0] }}</a>
              </th>
              <td>{{ x }}</td>
              <td>{{ op }}</td>
              <td>{{ y }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        模块间共用片段编号及时间轴。图中同一个操作模式节点可以关联多个动作实例，每个实例保留独立的状态统计。模型读取训练路径时，以数值向量补充语言描述，避免仅依据类别名称生成固定形状。
      </p>
    </template>
    <template v-else-if="topic === 'discussion'">
      <h2>7.1　经验信息对预测的影响</h2>
      <p v-if="d?.off && d.control">
        在第 {{ d.p.epoch }} 轮，固定权重时的 Δ使用 为
        {{ fmt(d.off.ade - d.model.ade, 5) }}，独立重训的 Δ收益 为
        {{ fmt(d.control.ade - d.model.ade, 5) }}。{{
          d.off.ade > d.model.ade && d.control.ade < d.model.ade
            ? '屏蔽图输入损害了已有模型的整段预测，但独立训练的无图模型误差更低。这说明当前模型使用了图信息，尚无证据证明图条件训练具有稳定优势。'
            : d.off.ade < d.model.ade && d.control.ade > d.model.ade
              ? '与无图重训相比，完整模型的误差略低。但直接屏蔽图输入也降低了误差，不能据此确认图信息对预测有稳定贡献。'
              : '两种干预的对象不同，需分别解释推理依赖和训练增益。'
        }}同一模型对轨迹中段和末点的预测也可能产生相反变化，因而需要结合逐步误差判断收益出现的位置。
      </p>
      <h2>7.2　示范来源的影响</h2>
      <p v-if="d">
        验证集共 {{ d.refs.length }} 个窗口，按原片分组后分别为
        {{ d.groups.map((k) => d.refs.filter((r) => r.sha256 === k).length).join('、') }}
        个。窗口均值为 {{ fmt(d.model.ade, 5) }}，原片等权均值为
        {{
          fmt(d.model.macro, 5)
        }}。来自同一原片的窗口可能共享视角及操作者，不能把它们视为独立操作者。现有分组仅能评价跨原片表现。
      </p>
      <section v-if="d?.control && d.groups.length > 1">
        <table class="research-table">
          <caption>
            表 9　验证来源敏感性分析（固定模型）
          </caption>
          <thead>
            <tr>
              <th>移除原片的窗口</th>
              <th>余下窗数</th>
              <th>完整策略 ADE</th>
              <th>无图重训 ADE</th>
              <th>Δ收益</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(source, i) in d.groups">
              <th>
                {{
                  d.refs
                    .filter((r) => r.sha256 === source)
                    .map((r) => r.code)
                    .join('、')
                }}
              </th>
              <td>{{ d.refs.filter((r) => r.sha256 !== source).length }}</td>
              <td>{{ fmt(avg(d.model.omissions[i]), 5) }}</td>
              <td>{{ fmt(avg(d.control.omissions[i]), 5) }}</td>
              <td>
                {{ fmt(avg(d.control.omissions[i]) - avg(d.model.omissions[i]), 5) }}
              </td>
            </tr>
          </tbody>
        </table>
        <p>{{ sensitivity(d) }}逐部移除仅改变汇总样本，不增加独立示范的数量。</p>
      </section>
      <section v-if="revised">
        <h2>7.3　方向偏差的来源</h2>
        <p>
          在 {{ revised.base.rows.length }} 个验证窗中，原策略有
          {{ revised.base.rows.filter((v) => v.end[0] > 0 && v.end[1] > 0).length }}
          个末点位于观测终点右下方。与参照末点位移夹角小于 90° 的窗口仅有
          {{ revised.base.count }}
          个。训练样本少且不同场景共享大部分图路径，模型可能学到了相近的位移模板。屏蔽图谱前后的差异不足以单独解释方向偏差。
        </p>
        <p>
          方向校正后，ADE 从 {{ fmt(revised.base.ade, 6) }} 变为
          {{ fmt(revised.selected.ade, 6) }}，FDE 从 {{ fmt(revised.base.fde, 6) }} 变为
          {{ fmt(revised.selected.fde, 6) }}。仅依赖历史位置的预测器对应为
          {{ fmt(revised.geometry.ade, 6) }} 和 {{ fmt(revised.geometry.fde, 6) }}。在
          {{ revised.selected.rows.filter((r) => r.gate === 0).length }}
          个窗口中，原策略权重为零。校正后轨迹行程为光流参照的
          {{
            fmt((100 * revised.selected.travel) / revised.selected.refTravel, 1)
          }}%。平均位置误差不能单独反映摆动和停留节律的复现程度。<a href="#results/direction"
            >方向校正实验</a
          >
        </p>
      </section>
      <h2>7.4　操作节律的可预测性</h2>
      <p>
        <a href="#results/retrieval">状态检索实验</a>在同一划分上对三种条件分别训练五次。按窗口平均，节律检索的频率绝对误差为 0.2005 Hz，低于无图组的 0.2415 Hz。
        以打乱组为参照，仅两次训练的频率误差更低。三个验证来源等权时，两组的差距缩至 0.0007 Hz。
        真实图谱组的平均位置误差及摆幅误差均高于无图组。经验输入改变了生成的节律，现有证据尚不能将改善单独归因于关系的正确匹配。
      </p>
      <h2>7.5　相似示范的预测价值</h2>
      <p>
        <a href="#results/corpus">独立测试</a>使用 66 部未参与训练或选轮的教学原片。真实图谱分给同节律示范的权重为 37.55%，打乱后为 23.56%。同类示范较易被召回，但真实图谱组的频率绝对误差为 0.535 Hz，无图组为 0.497 Hz。逐片配对后，误差降幅的 95% 区间为 −0.07648 至 0.00027 Hz。
      </p>
      <p>
        示范的平均横向摆幅为画面对角线的 0.952%，平均换向频率为 0.696 Hz。真实图谱组分别预测为 0.645% 和 1.126 Hz，呈现偏小且偏快的摆动。模型按局部相似性混合三段参考位移，并未显式对齐换向时刻。不同示范的相位差可能削弱摆幅，视觉跟踪噪声也可能增加换向计数。两种解释仍需分开验证。
      </p>
      <h2>7.6　相位校正的适用范围</h2>
      <p><a href="#results/phase">复验</a>沿用相同的 66 部留出原片。平滑解码、摆幅监督和节律监督加入后，相位对齐组的平均摆幅增至画面对角线的 0.799%，频率降至 0.751 Hz。逐窗摆幅误差仅从 0.507 降至 0.500 %D。总体均值接近示范，仍可能掩盖单个动作的幅度误差。</p>
      <p>保持解码器和训练损失相同，仅关闭相位旋转重训，频率误差从 0.316 降至 0.304 Hz。七项指标的原片配对差值区间均包含零。相位只能描述重复运动在周期中的位置。短暂驻留、突然换向和后续节律切换可能偏离按观测主频外推的动作。停留误差较无图组增加 12.03%，需要单独考察低速段的起止时刻。</p>
      <h2>7.7　低速时段的可预测性</h2>
      <p><a href="#results/context">情境选择实验</a>重新核对了轨迹形态。整段回归的平均行程仅为参照的 25.7%。引入一段训练示范的局部变化后，该比值升至 92.4%，但位置误差从 0.04623 增至 0.04884，错相对照也达到 90.0%。逐点更新改善了位置精度，尚未证明模型能够提前判断换向时刻。本实验对原始跟踪点重新取样，误差不能直接同前两轮比较。另以完整前段确定推进方向，按长期情境选择示范，终点误差从错配示范的 0.07154 降至 0.06573。多尺度续写的最大偏移仅为观测的 56.7%，恢复局部摆动仍不足以保证路径方向正确。</p>
      <p><a href="#results/intent">空间推进实验</a>以四步为一段，分别评估阶段预测和轨迹实际复现。教学测试集每四点更新时，意图引导的平均位置误差为 0.01944。相对无图谱模型，原片级平均误差减少 0.00059，95% 区间为 [0.00025, 0.00096]。整段预测的差值区间跨越零。光流复核集的七个窗口中，整段预测误差为 0.04399，高于上一版推进趋势的 0.04106。这一差异表明短时位置改进尚未推广到长程光流轨迹。</p>
      <p><a href="#results/audit">跨方法复验</a>进一步区分位置预测和动作复现。每四步更新时，PatchTST 的平均位置误差为 0.01728。恢复阶段内的运动变化后，该误差为 0.01761，停留时长误差由 0.763 秒降至 0.578 秒。去掉跨片图谱的平均位置误差为 0.01749，打乱时序的阶段宏 F1 略高于校正模型。现有数据尚不足以证明跨片经验关系能稳定改善操作轨迹。七个光流复核窗口追踪的是发光中心，缺少同一物理点的独立标注。</p>
      <p><a href="#results/stage">动作阶段实验</a>沿用上轮原片和检索路径。完整模型的停留时长绝对误差降低 35.54%，低速错时率从 34.43% 降至 31.95%。相较无图组，完整模型只减少 0.00031 s，配对差的 95% 区间为 [−0.00488, 0.00567] s。关闭图谱阶段输入重训后，时长误差为 0.3428 s，仍低于完整模型。时长改善主要出现在各组共享的阶段调速框架中。</p>
      <p>训练样本中，推进、换向和停留分别占 8,132、1,216 和 2,716 步。直接按最大概率分类时，模型始终选取推进。按类别先验校正后，完整模型的阶段宏 F1 从 0.272 升至 0.316，但由生成位移计算的宏 F1 从 0.340 降至 0.339。全窗低速占比更容易预测，正确识别每一次换向和停留仍有困难。</p>
      <p>将训练集停留占比的中位数用于全部留出窗口，误差已达 0.3535 s。完整模型比该基线仅少 0.0077 s。尤其在 15 个间歇停留窗口中，实际平均停留 1.280 s，预测只有 0.588 s，说明估计仍偏向常见时长。该分组来自自动标记，仅用于误差分析。</p>
      <h2>7.8　经验解释的边界</h2>
      <p>
        二维光流保留了可见位移，也包含镜头运动和局部亮度变化。操作模式判别和意图归纳缺少独立的专家真值。较低的预测误差意味着模型接近选定的视觉参照，不能单独证明其掌握了操作者的意图。仿真把整段轨迹定向后映射到给定工件，用于检查运动学表现，不能据此推算真实空间精度或作业质量。
      </p>
    </template>
    <template v-else>
      <h2>从示范证据到连续动作</h2>
      <p><a href="#results/corpus">教学原片独立评估</a>表明，利用当前状态检索经验可以提高同类示范的检索权重。<a href="#results/phase">相位复验</a>中，完整模型相较无图组的平均位置误差降低 1.16%，终点误差降低 3.16%，频率误差上升 2.42%，停留误差上升 12.03%。<a href="#results/stage">引入阶段调速后</a>，完整模型对无图组的平均位置误差降低 1.78%，频率误差降低 6.37%，但摆幅误差升高 4.83%。和打乱图谱相比，位置、频率和停留时长的误差差值区间均包含零，尚不能证明正确匹配的经验图谱能稳定提高连续动作生成精度。</p>
      <p>
        本文研究了连续操作中的局部节律，建立了可定位到原片的经验表示。动作识别给出操作模式和交互点轨迹，经验图把情境解释同状态驻留及转移联系起来。基于
        Fast-RUA 的策略读取训练图和当前前缀，在图像平面预测后续运动。
      </p>
      <p v-if="d">
        在先导实验的 {{ d.s.train }} 个训练窗口和 {{ d.refs.length }} 个验证窗口上，图条件策略的 ADE 和 FDE
        分别为 {{ fmt(d.model.ade, 5) }} 和 {{ fmt(d.model.fde, 5) }}。按窗口 ADE 评价，{{
          d.best.name
        }}误差最低。{{
          d.control && d.control.ade <= d.model.ade
            ? '独立无图模型在此划分上并未落后。'
            : '当前比较仅限这一训练记录。'
        }}本研究支持对经验路径开展逐窗追溯和干预分析，现有样本尚不足以证明跨操作者泛化。
      </p>
      <p>
        <template v-if="revised"
          >校正策略和独立无图校正的 ADE 分别为 {{ fmt(revised.selected.ade, 6) }}、{{
            fmt(revised.noGraph.ade, 6)
          }}。校正策略复用了原验证集，现有证据尚不足以将预测改善归因于图谱。</template
        >
        区分动作复现与经验学习，还需要在相近几何条件下取得不同操作者的重复示范，独立标记转向时刻和停留区间。这样才能将视觉跟踪误差、个体差异及模型预测偏差分开估计。
      </p>
    </template>
    <p v-if="fault" role="alert">{{ fault }}</p>
    <p v-if="d" class="source">
      实验记录　<a href="#results">{{ d.s.id }}</a
      >　Epoch {{ d.p.epoch }}
    </p>
  </article>
</template>
