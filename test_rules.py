from rules import alerts, check_crowns

MISSING = {"quote": "", "status": "missing", "value_mm": None}


def crown(tooth, side=MISSING, bite=MISSING, thick=MISSING):
    return {"tooth": tooth, "side_contact": side, "bite_clearance": bite, "min_thickness": thick}


def words(quote):
    return {"quote": quote, "status": "words", "value_mm": None}


def number(quote, value):
    return {"quote": quote, "status": "number", "value_mm": value}


def test_wrong_tooth_number_is_read_from_the_note():
    assert check_crowns([crown(1)], "Crown #14, shade A2.")[0]["tooth"] == 14


def test_microns_become_millimetres():
    got = check_crowns([crown(18, bite=number("clearance 25 microns", 25))], "#18. Clearance 25 microns.")[0]
    assert got["bite_clearance"]["value_mm"] == 0.025 and got["bite_clearance"]["status"] == "number"


def test_made_up_quote_is_not_accepted():
    got = check_crowns([crown(14, side=words("tight contacts"))], "Crown #14, shade A2.")[0]
    assert got["side_contact"]["status"] == "unclear"


def test_vague_and_previous_need_a_question():
    assert check_crowns([crown(30, bite=words("bite a bit low"))], "#30. Bite a bit low.")[0]["bite_clearance"]["status"] == "unclear"
    got = check_crowns([crown(14)], "#14. Follow previous.")[0]
    assert all(got[k]["status"] == "unclear" for k in ("side_contact", "bite_clearance", "min_thickness"))


def test_request_for_the_other_tooth_is_not_copied():
    note = "Two crowns. #19: light contacts. #18: minimum thickness 0.8 mm."
    got = check_crowns([crown(19, thick=number("minimum thickness 0.8 mm", 0.8)), crown(18)], note)
    assert got[0]["min_thickness"]["status"] == "missing"


def test_wording_that_could_fool_the_rules():
    def side(quote):
        return check_crowns([crown(3, side=words(quote))], f"#3. {quote}.")[0]["side_contact"]["status"]

    def bite(quote, value):
        return check_crowns([crown(3, bite=number(quote, value))], f"#3. {quote}.")[0]["bite_clearance"]["status"]

    assert side("Do not make the contacts tight") == "unclear"
    assert side("Light contacts, tight contacts") == "unclear"
    assert side("Light mesial contact, tight distal contact") == "words"
    assert bite("Clearance at least 0.3 mm", 0.3) == "unclear"
    assert bite("Clearance 300", 300) == "unclear"
    assert bite("Clearance 0.3 mm", 0.3) == "number"
    assert alerts("#3. Contact me if you have questions.") == ["call"]


def test_call_and_remake():
    assert alerts("#3 remake. Please call me.") == ["call", "remake"]
