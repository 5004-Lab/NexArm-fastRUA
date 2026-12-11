let dialog;
let slot;
let original;
let trigger;

function openChart(panel, button) {
  if (dialog?.open) return;
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.className = 'chart-dialog';
    dialog.setAttribute('aria-labelledby', 'chart-dialog-title');
    dialog.innerHTML = '<header><strong id="chart-dialog-title"></strong><button type="button" autofocus>关闭</button></header><div class="chart-dialog-body"></div>';
    document.body.append(dialog);
    dialog.querySelector('button').onclick = () => dialog.close();
    dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
    dialog.addEventListener('close', () => {
      slot.replaceWith(original);
      trigger.focus({ preventScroll: true });
      original = slot = trigger = null;
    });
  }
  original = panel;
  trigger = button;
  const title = panel.querySelector('h2, h3')?.textContent ?? '图表';
  dialog.querySelector('strong').textContent = title;
  slot = document.createElement('div');
  slot.className = 'chart-dialog-slot';
  slot.style.height = `${panel.getBoundingClientRect().height}px`;
  slot.style.gridColumn = getComputedStyle(panel).gridColumn;
  panel.replaceWith(slot);
  dialog.querySelector('.chart-dialog-body').append(panel);
  dialog.showModal();
}

export function attachChartZoom(panel, clickImage = false) {
  const header = panel.querySelector('.panel-header');
  const title = header.querySelector('h2, h3').textContent;
  const button = Object.assign(document.createElement('button'), {
    type: 'button', textContent: '放大', className: 'chart-zoom-button', title: `放大${title}`,
  });
  button.setAttribute('aria-label', `放大${title}`);
  (header.querySelector('.trajectory-tools') ?? header).append(button);
  button.onclick = () => openChart(panel, button);
  const surface = panel.querySelector('.figure-surface, .range-body, svg');
  surface.addEventListener(clickImage ? 'click' : 'dblclick', () => openChart(panel, button));
}

export function installChartZoom() {
  document.querySelectorAll('#page-control .analysis-layout > .panel').forEach(panel => attachChartZoom(panel));
}
