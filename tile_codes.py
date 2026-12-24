"""Tile labels shared by MJAI files, the recognizer and native inference."""
from mahjong_engine import idx34_to_code

WINDS = '东南西北'
CODES = {c: c for c in map(idx34_to_code, range(27))}
CODES.update({c: f'{i+1}z' for i,c in enumerate('ESWNPFC')})
CODES.update({f'5{s}r': f'0{s}' for s in 'mps'})
MJAI = {v:k for k,v in CODES.items()}
