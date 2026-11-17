"""Headless Edge checks against an isolated running upload dashboard on :8767."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
from courtvision.uploads.storage import ROOT


def main():
    out = ROOT / 'outputs/upload_validation'
    out.mkdir(exist_ok=True)
    # Reuse the generated timestamp test input, not basketball accuracy evidence.
    import sys
    sys.path.insert(0, str(ROOT / 'tests'))
    from test_upload_workflow import video
    source = out / 'browser_vfr.mov'
    video(source)
    errors=[]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport=dict(width=1440,height=1000))
        page.on('pageerror', lambda error:errors.append(str(error)))
        page.goto('http://127.0.0.1:8767/')
        page.wait_for_function('window.CourtVisionReview?.data.records.length === 44')
        page.locator('[data-nav="pose"]').click()
        page.locator('#score').wait_for(state='visible')
        page.locator('[data-nav="court"]').click()
        assert page.locator('#court-summary').is_visible()
        page.locator('[data-nav="shooting"]').click()
        page.locator('#mode-upload').click()
        assert page.locator('#upload-workspace').is_visible()
        page.locator('#upload-file').set_input_files(source)
        page.locator('#upload-send').click()
        page.wait_for_function('!document.getElementById("upload-setup").hidden',timeout=60000)
        page.wait_for_function('document.getElementById("upload-frame-time").textContent.includes("Source frame")')
        page.get_by_text('Enter native-pixel coordinates instead of drawing', exact=True).click()
        for mark,coords in [('basket','30,4,45,14'),('shooting','0,0,64,48')]:
            page.locator('#upload-mark').select_option(mark)
            page.locator('#upload-coordinates').fill(coords)
            page.locator('#upload-apply-coordinates').click()
        page.locator('#upload-pose').uncheck()
        page.locator('#upload-model').select_option('cnn')
        page.screenshot(path=str(out/'upload_setup_desktop.png'),full_page=True)
        page.locator('#upload-analyse').click()
        page.wait_for_url('**/?run=*',timeout=120000)
        page.wait_for_function('window.CourtVisionReview?.data.run_id')
        assert page.locator('#shot-title').inner_text()=='No attempts detected'
        run_url=page.url
        page.reload()
        page.wait_for_function('window.CourtVisionReview?.data.run_id')
        assert page.locator('#model-select').inner_text()=='Trajectory 1D CNN'
        for name in ['pose','court','shooting']:
            page.locator(f'[data-nav="{name}"]').click()
            assert page.evaluate('document.body.dataset.page')==name
        page.set_viewport_size(dict(width=390,height=844))
        page.screenshot(path=str(out/'upload_mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'), 'Horizontal overflow'
        page.set_viewport_size(dict(width=1440,height=1000))
        page.goto('http://127.0.0.1:8767/')
        page.wait_for_function('window.CourtVisionReview?.data.records.length === 44')
        page.locator('#mode-live').click()
        page.locator('#live-sample').click()
        page.wait_for_function('document.getElementById("live-stop").disabled === false',timeout=90000)
        page.wait_for_function('document.getElementById("live-feed").currentTime > .2',timeout=90000)
        page.locator('#live-stop').click()
        page.wait_for_function('document.getElementById("live-sample").disabled === false',timeout=90000)
        browser.close()
    report=dict(browser='Headless Microsoft Edge', errors=errors, empty_run_url=run_url,
                checks=['44-shot recorded review/navigation','MP4/MOV upload and prepared VFR preview',
                        'pixel setup controls','real CNN room-mode job','empty result display',
                        'reopen without inference','three-page navigation','390px no overflow',
                        'live sample starts, decodes and stops'])
    (out/'browser_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    assert not errors, errors
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
