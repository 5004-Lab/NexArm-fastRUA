<script setup>
import { computed, useId } from 'vue'
import { steps } from './methods.js'
import Pane from './Pane.vue'
const props = defineProps({ id: String })
const uid = 'sig' + useId().replace(/\W/g, '')
const tags = computed(
  () =>
    ({
      study: ['视频观测', '局部响应', '动作预测'],
      dataset: ['片段 Ω', '八窗覆盖率', '特征拼接'],
      recognition: ['亮度峰值', '连续区间', '讲解窗口'],
      trajectory: ['画面观测', '校正轨迹', '背景漂移'],
      techniques: ['直线', '锯齿', '月牙', '三角'],
      detect: ['观测', '分段拟合', '断点'],
      patterns: ['来源 A', '来源 B', '归纳中心'],
      net: ['原片', '动作段', '操作模式'],
      encoding: ['关系图', '消息聚合', '前缀 K'],
      training: ['图像 I', '经验 K', '指令 u'],
      learning: ['控制多边形', '样条曲线', '变化区间'],
      results: ['观测前缀', '参考后缀', '预测后缀'],
    })[props.id],
)
const paths = [
  'M0 0L88 -6',
  'M0 0L15 -22L33 22L51 -22L69 22L88 0',
  'M0 0Q25 -23 12 -23Q49 0 25 23Q66 0 50 -23Q88 0 74 23',
  'M0 0L23 -23L32 23L0 0M41 0L64 -23L73 23L41 0',
]
const title = computed(() => steps[props.id][5])
</script>
<template>
  <Pane :title="title" :name="id + '-geometry'" graphic>
    <svg
      viewBox="0 0 460 201"
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      :aria-label="title"
      font-family="Arial,Microsoft YaHei,sans-serif"
      font-size="15"
      fill="#152c44"
    >
      <defs>
        <marker :id="uid" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
          <path d="M0 0L6 3 0 6Z" fill="#526d83" />
        </marker>
      </defs>
      <g v-if="id === 'techniques'">
        <g v-for="(path, i) in paths" :key="i" :transform="'translate(' + (12 + 112 * i) + ',0)'">
          <path d="M0 48H88" stroke="#98afbe" stroke-dasharray="4 3" />
          <path
            :d="path"
            transform="translate(0,48)"
            stroke="#0072bd"
            stroke-width="2.6"
            fill="none"
            stroke-linejoin="round"
          />
          <text x="44" y="94" text-anchor="middle">{{ tags[i] }}</text>
        </g>
        <g fill="none" stroke-width="2">
          <path d="M37 174L182 119" stroke="#6a859a" stroke-dasharray="5 3" />
          <path d="M37 174Q51 110 182 119" stroke="#0072bd" stroke-width="3" />
          <path d="M97 123V151" stroke="#d95319" />
          <path d="M273 156L351 112L414 160L273 156" stroke="#0072bd" fill="#e1f2ff" />
          <path d="M263 159Q343 56 430 161Q355 185 263 159Z" stroke="#d95319" stroke-dasharray="4 3" />
        </g>
        <text x="106" y="142" fill="#b44511" font-style="italic">b</text>
        <text x="40" y="196">弓高偏差</text>
        <text x="286" y="196">闭环面积比 η</text>
      </g>
      <g v-else-if="['dataset', 'recognition'].includes(id)">
        <rect x="156" y="14" width="205" height="139" fill="#edf6fd" />
        <g v-for="i in 9" :key="i">
          <path
            :d="'M' + (156 + (i - 1) * 25.625) + ' 14v139'"
            stroke="#a7bfce"
            stroke-dasharray="4 3"
          />
        </g>
        <g v-for="(name, j) in [id === 'dataset' ? '操作' : '弧光', '语音', '字幕']" :key="name">
          <text x="10" :y="47 + 45 * j">{{ name }}</text>
          <path :d="'M69 ' + (42 + j * 45) + 'H444'" stroke="#b5c4d0" />
          <rect
            v-for="([x, w], k) in [
              [
                [76, 42],
                [156, 205],
                [397, 28],
              ],
              [
                [95, 120],
                [236, 67],
                [311, 95],
              ],
              [
                [119, 63],
                [190, 95],
                [325, 90],
              ],
            ][j]"
            :key="k"
            :x="x"
            :width="w"
            :y="34 + j * 45"
            height="16"
            :fill="['#0072bd', '#d95319', '#007f71'][j]"
          />
        </g>
        <path d="M70 161H446" stroke="#304659" :marker-end="'url(#' + uid + ')'" />
        <text x="152" y="182">a</text>
        <text x="355" y="182">b</text>
        <text x="394" y="182">t / s</text>
        <text x="201" y="182">{{ id === 'dataset' ? '8 个子窗口' : '操作时段' }}</text>
      </g>
      <g v-else-if="['encoding', 'net', 'patterns', 'training'].includes(id)">
        <g v-for="(x, i) in [58, 222, 394]" :key="i" text-anchor="middle">
          <text :x="x" y="187">
            {{ id === 'training' ? ['输入模态', '特征融合', '监督损失'][i] : tags[i] }}
          </text>
          <path
            v-if="i < 2 && id !== 'training'"
            :d="'M' + (x + 51) + ' 88h57'"
            stroke="#526d83"
            stroke-width="2"
            :marker-end="'url(#' + uid + ')'"
          />
        </g>
        <template v-if="id === 'training'">
          <g v-for="(name, i) in tags" :key="name" text-anchor="middle">
            <rect x="14" :y="20 + i * 51" width="86" height="34" fill="#e7f3fc" stroke="#78a7cd" />
            <text x="57" :y="42 + i * 51">{{ name }}</text>
            <text x="393" :y="42 + i * 51" fill="#a43e0c">
              {{ ['轨迹误差', '经验差分', '文本损失'][i] }}
            </text>
            <path
              :d="'M100 ' + (37 + 51 * i) + ' L161 88M283 88 L355 ' + (37 + i * 51)"
              stroke="#496888"
              fill="none"
            />
          </g>
          <rect x="171" y="42" width="110" height="91" fill="#07558f" />
          <g fill="white" text-anchor="middle">
            <text x="226" y="80">Fast-RUA</text>
            <text x="226" y="108">LoRA</text>
          </g>
        </template>
        <template v-else-if="id === 'patterns'">
          <g v-for="(x, j) in [23, 195]" :key="x" :transform="'translate(' + x + ',22)'">
            <circle
              v-for="([a, b], k) in [
                [12, 23],
                [43, 15],
                [30, 54],
                [51, 68],
                [22, 106],
                [53, 112],
              ]"
              :key="k"
              :cx="a"
              :cy="b + (j ? 9 : 0)"
              :fill="k < 4 ? '#0072bd' : '#d95319'"
              r="6"
            />
            <ellipse
              cx="32"
              cy="42"
              rx="37"
              ry="49"
              stroke="#0072bd"
              stroke-dasharray="4 3"
              fill="none"
            />
          </g>
          <path d="M350 45h80M350 135h80" stroke="#7f97a8" stroke-width="2" />
          <circle cx="390" cy="45" r="11" fill="#0072bd" />
          <circle cx="390" cy="135" r="11" fill="#d95319" />
        </template>
        <template v-else>
          <g v-for="(x, i) in [57, 224]" :key="i" :transform="'translate(' + x + ',88)'">
            <path
              d="M-36 -50L0 0L36 48M-36 48L0 0L36 -50"
              fill="none"
              stroke="#61788e"
              stroke-width="2"
            />
            <circle
              v-for="([a, b], k) in [
                [-36, -50],
                [36, 48],
                [-36, 48],
                [36, -50],
                [0, 0],
              ]"
              :key="k"
              :cx="a"
              :cy="b"
              :r="k === 4 ? 18 : 11"
              :fill="k === 4 ? '#0072bd' : k === i ? '#d95319' : '#9bbad2'"
            />
          </g>
          <template v-if="id === 'encoding'">
            <g v-for="i in 4" :key="i">
              <rect
                v-for="j in 6"
                :key="j"
                :x="342 + j * 13"
                :y="23 + 20 * i"
                width="11"
                height="17"
                fill="#0072bd"
                :opacity="0.25 + ((i + 2 * j) % 6) * 0.14"
              />
            </g>
            <text x="393" y="146" text-anchor="middle">4 × 48</text>
          </template>
          <g v-else>
            <circle cx="394" cy="88" r="38" fill="#e1f2ff" stroke="#0072bd" />
            <text x="394" y="94" text-anchor="middle">Cₖ</text>
          </g>
        </template>
      </g>
      <g v-else>
        <g stroke="#d6e2eb"><path v-for="y in [40, 80, 120]" :key="y" :d="'M42 ' + y + 'H442'" /></g>
        <path d="M42 12V156H443" fill="none" stroke="#203b4d" stroke-width="1.5" />
        <text x="7" y="25">{{ id === 'trajectory' ? 'd' : 'q' }}</text>
        <text x="430" y="174">{{ id === 'trajectory' ? 's' : 'τ' }}</text>
        <g fill="none" stroke-width="2.7">
          <template v-if="id === 'trajectory'">
            <path
              d="M52 124L121 65L198 99L268 19L341 53L422 23"
              stroke="#93a7b8"
              stroke-dasharray="4 3"
            />
            <path d="M52 124L121 87L198 128L268 70L341 115L422 65" stroke="#0072bd" />
            <path
              d="M121 65V87M198 99V128M268 19V70M341 53V115M422 23V65"
              stroke="#d95319"
              stroke-width="1.8"
            />
          </template>
          <template v-else-if="id === 'detect'">
            <path
              d="M53 115L73 106L87 108L121 83L138 84L163 64L209 93L243 105L257 111L289 103L323 89L381 56L427 31"
              stroke="#93a7b8"
            />
            <path d="M53 119L163 65L257 116L427 33" stroke="#0072bd" />
            <path d="M163 25V156M257 25V156" stroke-dasharray="4 4" stroke="#d95319" />
          </template>
          <template v-else-if="id === 'results'">
            <path d="M48 122Q118 51 211 92" stroke="#93a7b8" />
            <path d="M211 92Q302 141 428 28" stroke="#0072bd" />
            <path d="M211 92Q309 122 428 85" stroke="#d95319" stroke-dasharray="7 4" />
            <path d="M211 32V156" stroke-dasharray="3 4" stroke="#879bad" />
            <path d="M428 28V85" stroke="#526d83" />
            <text x="382" y="51" fill="#152c44">FDE</text>
          </template>
          <template v-else>
            <rect x="156" width="169" height="131" y="25" fill="#edf6fd" />
            <path
              d="M49 126L110 27L205 37L265 144L342 144L428 26"
              stroke="#93a7b8"
              stroke-dasharray="4 4"
            />
            <path d="M49 126C110 27 152 8 226 87S352 177 428 26" stroke="#0072bd" />
            <path d="M156 25V155M325 25V155" stroke="#d95319" stroke-dasharray="3 4" />
          </template>
        </g>
        <g v-for="(t, i) in tags" :key="i">
          <path
            :d="'M' + (34 + i * 141) + ' 188h19'"
            :stroke="['#93a7b8', '#0072bd', '#d95319'][i]"
            stroke-width="3"
          />
          <text :x="59 + 141 * i" y="193" font-size="14">{{ t }}</text>
        </g>
      </g>
    </svg>
    <template #caption>{{ title }}</template>
  </Pane>
</template>
<style scoped>
svg {
  display: block;
  width: 100%;
  height: auto;
  max-height: 52vh;
}
</style>
