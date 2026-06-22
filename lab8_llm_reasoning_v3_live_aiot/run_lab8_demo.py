
from fastapi.testclient import TestClient
from app import app, OUTPUT_DIR
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

client = TestClient(app)

checks = []

def check(name, method, path, **kwargs):
    r = getattr(client, method)(path, **kwargs)
    ok = 200 <= r.status_code < 300
    checks.append((name, ok, r.status_code, r.text[:120]))
    if not ok:
        raise AssertionError(f"{name} failed: {r.status_code} {r.text}")
    return r.json()

check('health', 'get', '/health')
scenarios = check('scenarios', 'get', '/scenarios')
assert len(scenarios) >= 5
check('reset', 'post', '/live/reset?scenario_id=lab_overcrowded_high_co2')
check('state', 'get', '/live/state')
check('step', 'post', '/live/step')
check('update_sensor', 'post', '/live/update-sensor', json={'updates': {'co2_ppm': 1850, 'person_count': 35, 'vision_confidence': 0.82}})
ctx = check('context', 'get', '/context/lab_overcrowded_high_co2')
assert 'evidence_from_previous_labs' in ctx
cmp = check('compare_three_levels', 'get', '/compare-three-levels/lab_overcrowded_high_co2?mode=mock')
assert 'sensor_only' in cmp and 'sensor_plus_ai_models' in cmp and 'sensor_ai_llm' in cmp
cmp4 = check('compare_four_levels', 'get', '/compare-four-levels/lab_overcrowded_high_co2?mode=api')
assert 'sensor_ai_llm_mock' in cmp4 and 'sensor_ai_llm_selected' in cmp4
fire = check('fire_conflict', 'get', '/compare-three-levels/fire_alarm_conflict?mode=mock')
assert fire['sensor_ai_llm']['final_decision']['need_human_review'] is True
check('baseline_ai', 'get', '/baseline/ppe_danger_zone?level=ai')
vision = check('vision_reason_mock', 'post', '/vision-reason/fire_alarm_conflict?mode=mock', files={'image': ('projector_orange.jpg', b'fake-image', 'image/jpeg')})

passed = sum(1 for _, ok, _, _ in checks if ok)
failed = len(checks) - passed
summary_lines = [
    'LOCAL_PIPELINE_TEST_PASS',
    '',
    'TÓM TẮT',
    f'- Tổng số kiểm tra: {len(checks)}',
    f'- Số kiểm tra đạt: {passed}',
    f'- Số kiểm tra lỗi: {failed}',
    f'- Số kịch bản: {len(scenarios)}',
    f'- Context có bằng chứng từ các lab trước: {"Có" if "evidence_from_previous_labs" in ctx else "Không"}',
    f'- Mức rủi ro phương pháp chỉ cảm biến: {cmp["sensor_only"]["risk_level"]}',
    f'- Mức rủi ro phương pháp cảm biến + AI models: {cmp["sensor_plus_ai_models"]["risk_level"]}',
    f'- Mức rủi ro phương pháp cảm biến + AI models + LLM: {cmp["sensor_ai_llm"]["final_decision"]["risk_level"]}',
    f'- Phương pháp 4: {cmp4["fourth_method"]}',
    f'- Mức rủi ro phương pháp 4: {cmp4["sensor_ai_llm_selected"]["final_decision"]["risk_level"]}',
    f'- Provider phương pháp 4: {cmp4["sensor_ai_llm_selected"]["provider"]}',
    f'- LLM provider được dùng: {cmp["sensor_ai_llm"]["provider"]}',
    f'- Kịch bản cháy mâu thuẫn có yêu cầu người kiểm tra: {"Có" if fire["sensor_ai_llm"]["final_decision"]["need_human_review"] else "Không"}',
    f'- Provider của vision reasoning: {vision["provider"]}',
    f'- Mức rủi ro của vision reasoning: {vision["final_decision"]["risk_level"]}',
    '',
    'CHI TIẾT KIỂM TRA',
]
(OUTPUT_DIR / 'RUN_TEST_LOG.txt').write_text('\n'.join(summary_lines + [str(x) for x in checks]), encoding='utf-8')
print('LOCAL_PIPELINE_TEST_PASS')
print(f'Tóm tắt: {passed}/{len(checks)} kiểm tra đạt, số kịch bản={len(scenarios)}, llm_provider={cmp["sensor_ai_llm"]["provider"]}')
print(f'Wrote {OUTPUT_DIR / "RUN_TEST_LOG.txt"}')
