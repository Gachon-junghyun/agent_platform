1. 수정 요구가 아니니 그대로 두지만, 한 줄 개선만 하자면 run.py의 마지막 print를 state.summary + state.coverage_report["merged"]["missing"] 정도만 같이 출력해도 사용자 goal 충족도가 훨씬 올라갑니다.

2. 한번 수행한 task -> log 전체 저장 일부 참조해서 사용하는 기능 추가 -> task로 자동 생성

3. 필요한 task로