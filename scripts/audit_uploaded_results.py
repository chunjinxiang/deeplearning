"""Inspect combined playback/overlay synchronization and real job cancellation."""
import json
import shutil
from playwright.sync_api import sync_playwright
from courtvision.uploads.storage import ROOT, Store, read, sha, write


def main():
    source=Store()
    run=next(r for r in source.list('runs') if r['state']=='completed' and r['settings']['model']=='gru')
    target=Store(ROOT/'outputs/upload_browser_validation')
    for kind,key in [('uploads',run['upload_id']),('runs',run['id'])]:
        destination=target.path(kind,key)
        if not destination.exists():
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(source.path(kind,key),destination)
        assert sha(source.path(kind,key)/'manifest.json')==sha(destination/'manifest.json')
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport=dict(width=1440,height=1000))
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(f"http://127.0.0.1:8767/?run={run['id']}#pose")
        page.wait_for_function('window.CourtVisionReview?.data.records.length === 3')
        page.locator('#release').click()
        page.wait_for_function('document.getElementById("pose-overlay").hidden === false',timeout=30000)
        assert '/ 100' in page.locator('#score').inner_text()
        assert 'release:' in page.locator('#pose-phases').inner_text()
        assert 'Largest joint difference:' in page.locator('#pose-joint').inner_text()
        align=page.locator('#pose-frame').inner_text()
        shot=page.evaluate('window.CourtVisionReview.data.records[0].shot_id')
        page.screenshot(path=str(ROOT/'outputs/upload_validation/upload_pose_desktop.png'),full_page=True)
        page.locator('#pose-speed').select_option('0.5')
        assert page.evaluate('document.getElementById("video").playbackRate')==.5
        page.locator('[data-nav="court"]').click()
        assert page.locator('#selection-label').inner_text()=='Shot 1 selected'
        page.locator('[data-nav="shooting"]').click()
        assert page.evaluate('document.getElementById("video").playbackRate')==1
        page.locator('.shot').nth(2).click()
        assert page.locator('#outcome').inner_text()=='Unknown'
        page.locator('[data-nav="pose"]').click()
        page.wait_for_function('document.getElementById("pose-overlay").hidden === true')
        assert page.locator('#score').inner_text()=='Score unavailable'
        page.locator('.shot').nth(0).click()
        page.locator('#release').click()
        page.wait_for_function('document.getElementById("pose-overlay").hidden === false')
        # Real worker cancellation, and no completed result exposure afterwards.
        response=page.request.post('http://127.0.0.1:8767/api/upload-runs',data=dict(upload_id=run['upload_id'],settings=run['settings']))
        assert response.ok,response.text()
        job=response.json()['id']
        cancelled=page.request.post(f'http://127.0.0.1:8767/api/upload-runs/{job}/cancel')
        assert cancelled.ok and cancelled.json()['state']=='cancelled'
        assert page.request.get(f'http://127.0.0.1:8767/api/upload-runs/{job}/results').status==409
        assert page.request.get(f"http://127.0.0.1:8767/api/uploads/{run['upload_id']}/media",headers={'Range':'bytes=0-15'}).status==206
        browser.close()
    report=dict(errors=errors,run_id=run['id'],stable_shot_id=shot,skeleton_alignment=align,
                checks=['combined run reopened','release seek + skeleton visible','phase scores and largest joint',
                        'selection shared across three pages','speed resets leaving pose','uncertain shot hides skeleton/score',
                        'seek back restores correct skeleton','real queued/running job cancellation','cancelled results withheld','original playback retained'])
    write(ROOT/'outputs/upload_validation/combined_browser_report.json',report)
    assert not errors,errors
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
