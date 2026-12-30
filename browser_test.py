from playwright.sync_api import sync_playwright
from engine import sample
for i in range(10): sample(i+400)[0].save(f'/tmp/{i}.png')
with sync_playwright() as pw:
 b=pw.chromium.launch(headless=True)
 p=b.new_page(viewport={'width':1350,'height':950});p.on('pageerror',lambda e:print(e));p.set_default_timeout(20000)
 p.goto('http://127.0.0.1:8000');p.wait_for_selector('.item');print(p.locator('body').inner_text())
 p.screenshot(path='dashboard.png',full_page=True)
 p.locator('#metrics').click();p.locator('#close').click()
 p.locator('#train').click()
 with p.expect_file_chooser() as f:p.locator('#pick').click()
 f.value.set_files([f'/tmp/{i}.png' for i in range(8)])
 p.wait_for_function("document.querySelector('#model').textContent.includes('Custom')")
 with p.expect_file_chooser() as f:p.locator('#choose').click()
 f.value.set_files(['/tmp/8.png','/tmp/9.png']);p.wait_for_selector('.item')
 p.locator('#factor').press('ArrowRight');p.locator('#apply').click()
 p.wait_for_function("document.querySelector('#apply').disabled===false")
 for id in ['csv','json','save']:
  with p.expect_download() as d:p.locator('#'+id).click()
  print(d.value.suggested_filename)
 p.set_viewport_size({'width':375,'height':800});assert p.evaluate('document.body.scrollWidth') <= 375
 b.close()
