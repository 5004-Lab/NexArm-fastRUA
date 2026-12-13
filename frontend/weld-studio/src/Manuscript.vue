<script setup>
import { ref, shallowRef, onMounted, onUnmounted } from 'vue'
import { request, fmt } from './research.js'
import { compare, avg } from './forecast.js'
import { sections } from './methodBank.js'
import ConceptImage from './ConceptImage.vue'
const props = defineProps({ topic: String })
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
    '定位操作时窗，提取交互点位移，判别运枪手法',
    '可回看的轨迹片段',
  ],
  ['discovery', '轨迹片段、局部证据', '解析情境，分解运动基元，连接原片证据', '带时序属性的经验图'],
  [
    'generation',
    '冻结训练图、图像、前缀',
    '投影路径属性，适配多模态基座，解码后续位置',
    '未来 32 步二维轨迹',
  ],
]
</script>
<template>
  <article class="prose">
    <template v-if="topic === 'overview'">
      <h2 class="paper-title">基于焊工操作经验图谱的运枪轨迹预测方法</h2>
      <p class="lead">
        <strong>摘要　</strong
        >教学录像保存了焊工的动作过程，却很少直接说明操作者为何在某处改变节律。本文将操作经验表述为情境下可复查的运动规律，利用图像位移和时标讲解识别局部手法，以运动基元刻画状态切换，并将带有时间属性的经验路径注入
        Fast-RUA，预测未观测的后续动作。<template v-if="d"
          >在 {{ d.groups.length }} 部留出原片的 {{ d.refs.length }} 个窗口上，完整策略的平均位移误差为
          {{ fmt(d.model.ade, 5) }}，末点误差为 {{ fmt(d.model.fde, 5) }}。<template
            v-if="d.control && d.off"
            >推理时屏蔽图输入后，平均位移误差为 {{ fmt(d.off.ade, 5) }}，独立无图模型为
            {{ fmt(d.control.ade, 5) }}。</template
          ></template
        >实验区分模型对既有图输入的依赖和独立重训后的预测收益。
      </p>
      <p class="keywords"><b>关键词　</b>操作经验　运枪节律　知识图谱　轨迹预测　示范学习</p>
      <section class="paper-intro">
        <h2>1　引言</h2>
        <p>
          在气体保护焊操作中，焊工需要根据接头的局部形状和施焊过程中观察到的变化，连续调节焊枪的运动。工艺文件可以给出作业条件，示范图可以标出焊枪经过的位置，但在一次具体操作中，焊工选择在何处减速、何时换向以及在两侧各停留多久，往往需要结合当时的情境加以判断。此类判断经反复实践逐渐形成，熟练焊工能够在操作中运用，却未必在讲解中逐一说明。随着焊接技能学习逐步从人工示教拓展到机器人自主学习，如何从示范中辨识这些局部调整，并将其转化为模型能够复用的知识，成为焊接操作自动化研究中的一个重要问题<a
            href="https://doi.org/10.1109/JAS.2020.1003518"
            >[1]</a
          ><a href="https://doi.org/10.1016/j.rcim.2025.103027">[2]</a>。
        </p>
        <p>
          本文将焊工在特定操作情境下，为实现局部作业目标而反复采用的运动调节规律称为<strong>运枪操作经验</strong>。这一概念包含两个相互依赖的方面。其一是动作发生的条件，即焊工在什么位置、针对何种变化作出调整。其二是调整的时间结构，即焊枪沿何种方向运动，运动速率如何变化，以及一次调整如何过渡至下一次调整。已有研究利用焊枪速度序列中的频域特征分析操作者行为<a
            href="https://www.ieee-jas.com/article/doi/10.1109/JAS.2020.1003518"
            >[1]</a
          >，说明操作过程包含可度量的节律信息。若能进一步确定这些信息所对应的局部情境，就有可能从一段完整示范中提炼出可用于解释后续动作的经验。
        </p>
        <p>
          以月牙形运枪为例。图 1
          所示教学片段中，焊工在讲解横向摆动时，特别指出应观察摆动一侧的熔合线。手法名称概括了往复运动的轮廓，讲解给出了应当关注的局部位置，而沿横向投影的位移序列则显示各次折返在时间上的差异。只保留“月牙形”这一标签，无法确定下一次折返发生的时刻。只记录离散位置，也难以解释操作者为何在一侧改变动作。因而，提取这类经验需要将讲解指向的情境和运动变化落实到同一段可回看的示范中。对于未在讲解中明确说明的操作意图，录像只能提供推断依据。
        </p>
        <ConceptImage topic="overview" />
        <p>
          围绕焊接经验的获取，现有工作已经从运动测量、技能存储和知识表征等方面开展了研究。Zhou 等<a
            href="https://doi.org/10.1016/j.rcim.2025.103027"
            >[2]</a
          >从焊工示范中提取运枪速度、角度和电弧长度等参数，构建可供机器人调用的技能库。这类方法能够将操作参数落实到具体作业中。普通教学视频通常缺少与图像同步的三维位姿及工艺信号，同一位置变化也可能由焊枪运动或相机移动造成。因此，从录像中能够直接量化的是可见交互点在图像平面上的运动，尚不能据此唯一确定焊枪的空间位姿。
        </p>
        <p>
          另一类研究关注隐性经验赖以形成的情境。Wang 等<a
            href="https://doi.org/10.1016/j.jmsy.2026.02.001"
            >[3]</a
          >将焊接检验中的视觉注意线索和回顾性报告组织为认知路径，使检验判断能够追溯至特定观察区域。对于连续运枪，这一思路还需回答一个问题。即使两次示范涉及相同的情境和动作，焊工仍可能采用不同的摆动周期或停留时间。仅将动作名称关联到情境节点，会使这两次示范在图中具有相同的描述。相反，若把整段轨迹直接存为示例，则难以区分哪些局部调节可以在另一段操作中复用。
        </p>
        <p>
          上述分析表明，从教学示范中学习运枪经验面临三个相互衔接的难点。首先，讲解与操作可能错时，局部遮挡又会改变可见运动，因而需要确定一段讲解对应的有效动作。其次，同一手法内部存在不同的运动节律，需要在保留示范来源的同时，描述局部动作的持续及转换规律。最后，经验通常以离散关系表达，而模型需要给出连续位置。要判断这些关系是否为动作生成提供了额外信息，必须在不读取待预测片段后半段的条件下，考察其对未来运动的预测作用。
        </p>
        <p>针对上述问题，本文提出基于焊工操作经验图谱的运枪轨迹预测方法。主要工作如下。</p>
        <ol class="contributions">
          <li>
            <strong>提出基于交互点跟踪的多模态运枪手法识别方法。</strong
            >以操作时窗为单位组织局部画面、时标讲解及交互点位移。采用首帧参照光流提取连续轨迹，将手法判别落实到具有时间边界的示范片段。
          </li>
          <li>
            <strong>提出基于运动基元的操作经验图谱构建方法。</strong
            >从示范中提取情境、动作及意图假设，利用隐状态描述运动过程，将驻留时间、行程及状态转移附着于对应动作，使同类手法下的不同调节方式可以分别表示。
          </li>
          <li>
            <strong>提出经验图谱引导的连续运枪轨迹预测方法。</strong>以 Fast-RUA<a
              href="https://roboterax.github.io/Fast-RUA/#abstract"
              >[4]</a
            >
            为基座，将经验路径的运动属性注入对应的语言表示，以样条和逐点残差解码后续位置。通过屏蔽图输入和独立无图重训，分别评价模型对图谱的依赖及图谱带来的预测收益。
          </li>
        </ol>
        <p>
          本文其余部分安排如下。第 2 节回顾运枪行为识别、操作经验表征和连续动作生成的相关研究。第 3
          节给出操作经验的定义及预测问题。第 4 节阐述所提出的方法。第 5
          节说明教学视频的整理、质量筛选及样本划分。第 6 节通过案例分析、消融实验和对比实验评价方法。第
          7 节讨论示范来源及观测条件对结论的影响。第 8 节总结全文。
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
                >Explicating visual tacit knowledge in industrial welding inspection with context-aware
                cognitive pathway graph</a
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
        <b>定义 1　运枪操作经验。</b
        >在给定作业情境下，操作者围绕局部目标调整运枪方向、速度和停留时机，并在同类情境中重复呈现的运动规律。一次示范为这一规律提供一个观测实例。重复出现的模式构成候选经验，其可复用性需要由独立示范检验。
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
        Δ<sub>使用</sub> = L(f<sub>θ</sub>(I,X,∅),Y) − L(f<sub>θ</sub>(I,X,G),Y)<br />Δ<sub>收益</sub> =
        L(f<sub>φ</sub>(I,X,∅),Y) − L(f<sub>θ</sub>(I,X,G),Y)
      </div>
      <p>
        第一项度量固定参数下模型对图信息的依赖，第二项度量重新训练后图条件方法的相对收益。两者取正分别表示误差下降。即使第一项为正，也不能据此推出第二项为正。
      </p>
    </template>
    <template v-else-if="topic === 'framework'">
      <h2>经验学习的总体框架</h2>
      <p>
        图 2
        给出从示范片段到轨迹预测的技术路线。离线阶段从时窗提取交互点序列，将时间统计附在带来源的语义关系上。在线阶段只读取冻结的训练图，以当前观测生成连续预测。留出片段的完整轨迹只用于事后评价和案例解释。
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
        模块间共用片段编号及时间轴。图中同一个手法节点可以关联多个动作实例，每个实例保留独立的状态统计。模型读取训练路径时，以数值向量补充语言描述，避免仅依据手法名称生成固定形状。
      </p>
    </template>
    <template v-else-if="topic === 'discussion'">
      <h2>7.1　经验信息对预测的影响</h2>
      <p v-if="d?.off && d.control">
        在第 {{ d.p.epoch }} 轮，固定权重时的 Δ使用 为 {{ fmt(d.off.ade - d.model.ade, 5) }}，独立重训的
        Δ收益 为 {{ fmt(d.control.ade - d.model.ade, 5) }}。{{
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
        {{ d.groups.map((k) => d.refs.filter((r) => r.sha256 === k).length).join('、') }} 个。窗口均值为
        {{ fmt(d.model.ade, 5) }}，原片等权均值为
        {{
          fmt(d.model.macro, 5)
        }}。来自同一原片的窗口可能共享视角及操作者，不能把它们视为独立焊工。现有分组仅能评价跨原片表现。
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
              <td>{{ fmt(avg(d.control.omissions[i]) - avg(d.model.omissions[i]), 5) }}</td>
            </tr>
          </tbody>
        </table>
        <p>{{ sensitivity(d) }}逐部移除仅改变汇总样本，不增加独立示范的数量。</p>
      </section>
      <h2>7.3　经验解释的边界</h2>
      <p>
        二维光流保留了可见位移，也包含镜头运动和弧光漂移。手法判别和意图归纳缺少独立的专家真值。较低的预测误差意味着模型接近选定的视觉参照，不能单独证明其掌握了焊工意图。仿真把整段轨迹定向后映射到给定工件，用于检查运动学表现，不能据此推算真实枪高、工艺参数或焊缝质量。
      </p>
    </template>
    <template v-else>
      <h2>从示范证据到连续动作</h2>
      <p>
        本文以运枪过程中的局部节律为研究对象，建立了可定位到原片的经验表示。动作识别给出手法和交互点轨迹，经验图把情境解释同状态驻留及转移联系起来。基于
        Fast-RUA 的策略读取训练图和当前前缀，在图像平面预测后续运动。
      </p>
      <p v-if="d">
        在 {{ d.s.train }} 个训练窗口和 {{ d.refs.length }} 个验证窗口上，图条件策略的 ADE 和 FDE 分别为
        {{ fmt(d.model.ade, 5) }} 和 {{ fmt(d.model.fde, 5) }}。按窗口 ADE 评价，{{
          d.best.name
        }}误差最低。{{
          d.control && d.control.ade <= d.model.ade
            ? '独立无图模型在此划分上并未落后。'
            : '当前比较仅限这一训练记录。'
        }}本研究支持对经验路径开展逐窗追溯和干预分析，现有样本尚不足以证明跨焊工泛化。
      </p>
      <p>
        区分动作复现与经验学习，还需要在相近几何条件下取得不同焊工的重复示范，独立标记转向时刻和停留区间。这样才能将视觉跟踪误差、个体差异及模型预测偏差分开估计。
      </p>
    </template>
    <p v-if="fault" role="alert">{{ fault }}</p>
    <p v-if="d" class="source">
      实验记录　<a href="#results">{{ d.s.id }}</a
      >　Epoch {{ d.p.epoch }}
    </p>
  </article>
</template>
