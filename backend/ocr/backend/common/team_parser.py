import re

COMMON = {
    # ICC Full Members & Associates
    'INDIA': 'IND', 'IND': 'IND', 'INDW': 'IND-W', 'IND W': 'IND-W',
    'AUSTRALIA': 'AUS', 'AUS': 'AUS', 'AUSW': 'AUS-W', 'AUS W': 'AUS-W',
    'ENGLAND': 'ENG', 'ENG': 'ENG', 'ENGW': 'ENG-W', 'ENG W': 'ENG-W',
    'PAKISTAN': 'PAK', 'PAK': 'PAK', 'PAKW': 'PAK-W', 'PAK W': 'PAK-W',
    'SOUTH AFRICA': 'SA', 'SA': 'SA', 'RSA': 'SA', 'SAW': 'SA-W', 'SA W': 'SA-W',
    'NEW ZEALAND': 'NZ', 'NZ': 'NZ', 'NZW': 'NZ-W', 'NZ W': 'NZ-W',
    'SRI LANKA': 'SL', 'SL': 'SL', 'SLW': 'SL-W', 'SL W': 'SL-W',
    'BANGLADESH': 'BAN', 'BAN': 'BAN', 'BANW': 'BAN-W', 'BAN W': 'BAN-W',
    'WEST INDIES': 'WI', 'WI': 'WI', 'WIW': 'WI-W', 'WI W': 'WI-W',
    'AFGHANISTAN': 'AFG', 'AFG': 'AFG',
    'IRELAND': 'IRE', 'IRE': 'IRE',
    'ZIMBABWE': 'ZIM', 'ZIM': 'ZIM',
    'NETHERLANDS': 'NED', 'NED': 'NED',
    'SCOTLAND': 'SCO', 'SCO': 'SCO',
    'NAMIBIA': 'NAM', 'NAM': 'NAM',
    'NEPAL': 'NEP', 'NEP': 'NEP',
    'OMAN': 'OMA', 'OMA': 'OMA',
    'UNITED ARAB EMIRATES': 'UAE', 'UAE': 'UAE',
    'UNITED STATES': 'USA', 'USA': 'USA',
    'CANADA': 'CAN', 'CAN': 'CAN',
    'PAPUA NEW GUINEA': 'PNG', 'PNG': 'PNG',
    'UGANDA': 'UGA', 'UGA': 'UGA',
    'HONG KONG': 'HK', 'HK': 'HK',
    'KENYA': 'KEN', 'KEN': 'KEN',
    'BERMUDA': 'BER', 'BER': 'BER',
    'JERSEY': 'JER', 'JER': 'JER',
    'SINGAPORE': 'SIN', 'SIN': 'SIN',
    'QATAR': 'QAT', 'QAT': 'QAT',
    'KUWAIT': 'KUW', 'KUW': 'KUW',
    'MALAYSIA': 'MAS', 'MAS': 'MAS',
    'THAILAND': 'THA', 'THA': 'THA',
    'ITALY': 'ITA', 'ITA': 'ITA',
    # IPL / WPL
    'CSK': 'CSK', 'MI': 'MI', 'RCB': 'RCB', 'KKR': 'KKR', 'SRH': 'SRH',
    'RR': 'RR', 'DC': 'DC', 'PBKS': 'PBKS', 'KXIP': 'KXIP', 'GT': 'GT', 'LSG': 'LSG',
    'MIW': 'MI-W', 'DCW': 'DC-W', 'RCBW': 'RCB-W', 'GGW': 'GG-W', 'UPW': 'UPW',
    # BBL
    'SIX': 'SIX', 'STA': 'STA', 'REN': 'REN', 'STR': 'STR', 'HUR': 'HUR', 'HEA': 'HEA', 'THU': 'THU',
    # PSL
    'LAH': 'LAH', 'KAR': 'KAR', 'ISL': 'ISL', 'PES': 'PES', 'QUE': 'QUE', 'MUL': 'MUL',
    'LQ': 'LQ', 'KK': 'KK', 'IU': 'IU', 'PZ': 'PZ', 'QG': 'QG', 'MS': 'MS',
    # CPL
    'TKR': 'TKR', 'GAW': 'GAW', 'BR': 'BR', 'SLK': 'SLK', 'JAM': 'JAM', 'SKN': 'SKN', 'ABF': 'ABF',
    # SA20 / ILT20 / MLC / The Hundred
    'MICT': 'MICT', 'JSK': 'JSK', 'PR': 'PR', 'PC': 'PC', 'SEC': 'SEC', 'DSG': 'DSG',
    'MIE': 'MIE', 'ADKR': 'ADKR', 'GG': 'GG', 'SW': 'SW', 'DV': 'DV',
    'MINY': 'MINY', 'SFU': 'SFU', 'SO': 'SO', 'TSK': 'TSK', 'WAF': 'WAF', 'LAKR': 'LAKR',
    'OVL': 'OVL', 'TRR': 'TRR', 'SOB': 'SOB', 'WEF': 'WEF', 'BPH': 'BPH', 'MNR': 'MNR', 'NOS': 'NOS', 'LNS': 'LNS',
}

_NON_TEAM_TOKENS = frozenset({
    'OV', 'OVS', 'OVER', 'OVERS', 'RUN', 'RUNS', 'WKT', 'WKTS', 'OUT', 'NOT',
    'CRR', 'RRR', 'DLS', 'DRS', 'PP', 'PPG', 'WIN', 'NEED', 'REQ', 'LAST',
    'THIS', 'BALL', 'FROM', 'TO', 'BY', 'AT', 'ON', 'IN', 'OF', 'FOR', 'THE',
    'AND', 'VS', 'DAY', 'INN', 'DEC', 'KM', 'KPH', 'MPH', 'KMPH', 'SR', 'AVG',
    'ECON', 'LIVE', 'HD', 'TV', 'ALL', 'SIX', 'FOUR', 'WIDE', 'BYE', 'LEG',
    'FREE', 'HIT', 'BOWL', 'BAT', 'NEW', 'OLD', 'END', 'TEA', 'LBW', 'PM', 'AM',
    'NO', 'YES', 'TIE', 'WON', 'LOST', 'DRAW', 'TRAIL', 'LEAD', 'MIN', 'MAX',
    'EST', 'IST', 'GMT', 'UTC', 'REV', 'UP', 'OFF', 'ON', 'REPLAY', 'SPEED',
})


def parse_team(text: str):
    t = re.sub(r'[^A-Z ]+', ' ', (text or '').upper()).strip()
    if not t:
        return None
    for k, v in sorted(COMMON.items(), key=lambda x: -len(x[0])):
        if re.search(rf'\b{re.escape(k)}\b', t):
            return v
    return None


def extract_scorebug_team(tokens):
    """Fallback: extract a 2-4 letter uppercase team code from tokens adjacent to score/over."""
    for tok in tokens:
        t = re.sub(r'[^A-Z ]+', ' ', str(tok or '').upper()).strip()
        for word in t.split():
            if 2 <= len(word) <= 4 and word.isalpha() and word not in _NON_TEAM_TOKENS:
                return COMMON.get(word, word)
    return None
