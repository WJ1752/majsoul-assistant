"""Local, versioned export of observations and decisions for external analysis."""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from adaptive import FEATURES
from mahjong_engine import idx34_to_code


def _now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def _candidate(c):
    data = asdict(c)
    del data['idx34']
    data['ukeire_tiles'] = {idx34_to_code(i): int(count) for i, count in c.ukeire_tiles}
    return data


class ReviewExport:
    def __init__(self, settings, planner):
        self.events = []
        self.previous = None
        self.board_id = None
        self.header = dict(schema='advisor.review.v1', started=_now(), settings=asdict(settings),
                           weights=dict(zip(FEATURES, planner.weights)),
                           guide={
            'task': '按当时可见信息分析关键选择、攻守、进张和点击异常。引用事件序号，区分识别误差和策略问题。',
            'aggression': '每条事件的攻守偏好，-10 最偏防守，0 均衡，10 最偏进攻。调整仅改变评分权重。',
            'expectation': '候选的 tenpai_samples 为达到有役听牌或自摸和牌的样本数，complete_samples 为自摸和牌的样本数，均以 forecast_samples 为分母。completion_turns 为和牌样本所用自摸巡数之和。分母为零时无估计。按役种校验自摸。仅评分按对手先和风险折现，样本数不折现，不代表实战胜率。',
            'tiles': 'm万 p筒 s索 z字，0为赤五，1z至7z依次为东南西北白发中。',
            'opponent_risks': '按对手拆分。seat 为相对座位，danger 为危险度，source 为 ron3-selfplay-v1 或 ron4-v1 时 exposure 为对应模型预测的对该家放铳概率，rule 时为规则权重，ron_points 为放铳给该家时的估点，模型判定无风险时置零。loss 为两者乘积。均为预测，不能作为实际输赢标签。',
            'seats': '从自家起按出牌顺序排列，只读 player_count 个座位。board 为本帧读数，match 会沿用本局上次可靠读数。remaining 为距 All Last 局数，-1 表示未知。',
            'score_source': 'frame 单帧校验，consensus 多帧一致，inferred 按总分推算一席，history 本局沿用，unknown 未确认。board.score_reads 为分席读数，空值表示未识别。',
            'events': '按时间记录变化。board_id 指最近一次识别快照。coverage 为牌面覆盖，preview 为预演，withheld 为未执行，cancelled 为点击取消。sent 和 retry 只表示已发送输入，confirmed 才是后续观察确认。可能漏帧，无法推断暗牌或未记录的结果。',
            'scores': 'shanten 牌形向听，ukeire 同向听下有役进张，route_shanten 有役路线向听（99 表示未找到），route_ukeire 有役路线进张，danger 为危险度，deal_in_points 为按各家风险加权的放铳损失估值（点，预测依据见 source），est_points 为自己估点，adaptive_score 为推演分（非概率）。forecast 为自摸进展评分，非胜率。forecast_depth 为每组最多自摸巡数，forecast_samples 为所有候选共同完成的组数。plan 为空时未用智能评分。候选未过滤立直、食替等限制，以 decision 为准。',
            'feedback': '如证据充分，可另附以下格式 JSON，仅调整有证据支持的项。正数增强偏好，单次每项 -1 至 1。',
            'example': {'schema': 'advisor.feedback.v1', 'delta': dict.fromkeys(FEATURES, 0)},
        })

    def record(self, session, message):
        action = session.decision
        confirmed = session.confirmed
        key = (session.round.number, session.phase, session.prompts, session.clicks,
               message, session.last_board_key, action, confirmed, session.input_status, session.planner.aggression)
        recognition = getattr(session, 'recognition', None)
        key += (recognition, session.planner.match.scores)
        if key == self.previous:
            return
        self.previous = key
        seq = len(self.events) + 1
        event = dict(id=seq, at=_now(), round=session.round.number, phase=session.phase,
                     aggression=session.planner.aggression,
                     prompts=session.prompts, message=message, clicks=session.clicks, retries=session.retries)
        if recognition:
            event['recognition'] = recognition
        if action:
            event['decision'] = asdict(action)
            event['input'] = session.input_status
        if confirmed:
            event['confirmed'] = asdict(confirmed)
        if session.analysis:
            _, rec, advice, ms = session.analysis
            self.board_id = seq
            event['score_source'] = session.score_tracker.source
            event.update(board=asdict(rec.board), confidence=round(float(rec.avg_confidence), 3),
                         threat=round(session.planner.threat, 3),
                         match=asdict(session.planner.match), analysis_ms=round(ms),
                         shanten=advice.current_shanten, plan=advice.plan,
                         effective_round=session.planner.round_label,
                         effective_seat=session.planner.seat_wind,
                         last_discard_seat=session.planner.last_discard_seat,
                         current_ukeire=advice.current_ukeire, current_points=advice.current_points,
                         route_shanten=advice.route_shanten if not advice.candidates else None,
                         route_ukeire=advice.route_ukeire if not advice.candidates else None,
                         forecast_depth=advice.forecast_depth, forecast_samples=advice.forecast_samples,
                         candidates=[_candidate(c) for c in advice.candidates])
        elif not session.round.active:
            self.board_id = None
        event['board_id'] = self.board_id
        self.events.append(event)

    def stop(self, message):
        self.header.update(stopped=_now(), stop_reason=message)

    def save(self, path):
        data = dict(self.header, exported=_now(), events=self.events.copy())
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        Path(path).write_text(payload, encoding='utf-8')

