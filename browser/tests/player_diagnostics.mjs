// The player flushes buffered logs in the asynchronous <details> toggle handler.
export async function openDiagnostics(page) {
  await page.locator('#diagnostics').evaluate(async panel => {
    if (panel.open) return;
    const toggled = new Promise(resolve => panel.addEventListener('toggle', resolve, { once: true }));
    panel.open = true;
    await toggled;
  });
}
