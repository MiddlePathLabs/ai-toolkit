export interface QueuedPosition {
  id: string;
  queue_position: number;
}

export function moveQueuedJob(
  rows: QueuedPosition[],
  source: QueuedPosition,
  target: QueuedPosition,
): QueuedPosition[] | null {
  const from = rows.findIndex(row => row.id === source.id && row.queue_position === source.queue_position);
  const to = rows.findIndex(row => row.id === target.id && row.queue_position === target.queue_position);
  if (from < 0 || to < 0) return null;
  if (from === to) return [];

  const newOrder = [...rows];
  newOrder.splice(from, 1);
  newOrder.splice(to, 0, rows[from]);
  const hasTies = rows.some((row, index) => index > 0 && row.queue_position === rows[index - 1].queue_position);
  const previous = new Map(rows.map(row => [row.id, row.queue_position]));
  return newOrder
    .map(({ id }, index) => ({ id, queue_position: hasTies ? index + 1 : rows[index].queue_position }))
    .filter(row => previous.get(row.id) !== row.queue_position);
}
