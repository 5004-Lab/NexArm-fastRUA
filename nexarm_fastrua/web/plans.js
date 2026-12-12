function describePlan(plan) {
  if (plan.kind === 'park') return ['机械臂复位'];
  if (plan.kind === 'observe') return ['只观察与回答，不下发运动'];
  const orders = {given:'指定顺序',left_to_right:'从左到右',right_to_left:'从右到左'};
  const lines = plan.steps.map(s => {
    const items = s.targets.join(' → ') || (s.count ? s.count+' 个积木' : '全部桌面积木');
    return orders[s.order]+'　'+items+'　放入 '+s.destination;
  });
  if (plan.reset_before) lines.unshift('开始前复位');
  if (plan.reset_after) lines.push('完成后复位');
  return lines;
}
