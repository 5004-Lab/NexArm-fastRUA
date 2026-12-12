function describePlan(plan) {
  if (plan.kind === 'park') return ['机械臂复位'];
  if (plan.kind === 'observe') return ['只观察与回答，不下发运动'];
  const orders = {given:'指定顺序',left_to_right:'从左到右',right_to_left:'从右到左'};
  const lines = plan.steps.map(s => {
    if (s.order === 'one_by_one') {
      const count = s.count ? s.count+' 把' : '全部';
      return '逐把测量并抓放　'+count+(s.targets[0]==='yellow screwdriver'?'黄色':'')+'螺丝刀　放入绿色容器';
    }
    const items = s.targets.length && s.count===null ? '清点全部 '+s.targets.join('、') :
      s.targets.join(' → ') || (s.count ? s.count+' 个积木' : '全部桌面积木');
    return orders[s.order]+'　'+items+'　放入 '+s.destination;
  });
  if (plan.reset_before) lines.unshift('开始前复位');
  if (plan.reset_after) lines.push('完成后复位');
  return lines;
}
