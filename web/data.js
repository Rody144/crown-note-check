const DATA = {
 "model": "qwen2.5vl:7b",
 "measured": {
  "tooth": 3,
  "bite_gap_mm": 0.344,
  "side_gap_mm": {
   "distal": -0.04,
   "mesial": -0.042
  },
  "biting_thickness_mm": 1.198
 },
 "examples": [
  {
   "note": "Crown #3. Light contact, 0.3 mm clearance, minimum thickness 1.5 mm.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "Light contact",
      "status": "words",
      "value_mm": null,
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": "judge"
      }
     },
     "bite_clearance": {
      "quote": "0.3 mm clearance",
      "status": "number",
      "value_mm": 0.3,
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": "met"
      }
     },
     "min_thickness": {
      "quote": "minimum thickness 1.5 mm",
      "status": "number",
      "value_mm": 1.5,
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": "not_met"
      }
     }
    }
   ],
   "alerts": []
  },
  {
   "note": "#3 zirconia. Contacts slightly tight, about 50 microns. In occlusion.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "Contacts slightly tight, about 50 microns.",
      "status": "number",
      "value_mm": 0.05,
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": "met"
      }
     },
     "bite_clearance": {
      "quote": "In occlusion.",
      "status": "words",
      "value_mm": null,
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": "not_met"
      }
     },
     "min_thickness": {
      "quote": "",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": null
      }
     }
    }
   ],
   "alerts": []
  },
  {
   "note": "#3 zirconia, shade A2. Normal contacts, out of occlusion. Minimum thickness 1.0 mm.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "Normal contacts",
      "status": "words",
      "value_mm": null,
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": "judge"
      }
     },
     "bite_clearance": {
      "quote": "out of occlusion",
      "status": "words",
      "value_mm": null,
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": "met"
      }
     },
     "min_thickness": {
      "quote": "Minimum thickness 1.0 mm",
      "status": "number",
      "value_mm": 1.0,
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": "met"
      }
     }
    }
   ],
   "alerts": []
  },
  {
   "note": "#3. Contacts not too tight, not too loose. Keep the bite a bit low.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "Contacts not too tight, not too loose.",
      "status": "unclear",
      "value_mm": null,
      "why": "no usual lab word or number",
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": null
      }
     },
     "bite_clearance": {
      "quote": "Keep the bite a bit low.",
      "status": "unclear",
      "value_mm": null,
      "why": "no usual lab word or number",
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": null
      }
     },
     "min_thickness": {
      "quote": "",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": null
      }
     }
    }
   ],
   "alerts": []
  },
  {
   "note": "#3. Light contacts. I want firm biting contact, and leave 0.5 mm occlusal clearance.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "Light contacts.",
      "status": "words",
      "value_mm": null,
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": "judge"
      }
     },
     "bite_clearance": {
      "quote": "leave 0.5 mm occlusal clearance.",
      "status": "unclear",
      "value_mm": null,
      "why": "asks for both contact and a gap",
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": null
      }
     },
     "min_thickness": {
      "quote": "null",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": null
      }
     }
    }
   ],
   "alerts": []
  },
  {
   "note": "#3, shade A2. Follow previous.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "",
      "status": "unclear",
      "value_mm": null,
      "why": "the note points to an earlier case",
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": null
      }
     },
     "bite_clearance": {
      "quote": "",
      "status": "unclear",
      "value_mm": null,
      "why": "the note points to an earlier case",
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": null
      }
     },
     "min_thickness": {
      "quote": "",
      "status": "unclear",
      "value_mm": null,
      "why": "the note points to an earlier case",
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": null
      }
     }
    }
   ],
   "alerts": []
  },
  {
   "note": "#3 zirconia A2.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": null
      }
     },
     "bite_clearance": {
      "quote": "",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": null
      }
     },
     "min_thickness": {
      "quote": "",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": null
      }
     }
    }
   ],
   "alerts": []
  },
  {
   "note": "#3 remake, please call me. Light occlusion.",
   "crowns": [
    {
     "tooth": 3,
     "side_contact": {
      "quote": "",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "distal": -0.04,
        "mesial": -0.04
       },
       "verdict": null
      }
     },
     "bite_clearance": {
      "quote": "Light occlusion.",
      "status": "words",
      "value_mm": null,
      "design": {
       "measured": {
        "gap": 0.34
       },
       "verdict": "judge"
      }
     },
     "min_thickness": {
      "quote": "",
      "status": "missing",
      "value_mm": null,
      "design": {
       "measured": {
        "thickness": 1.2
       },
       "verdict": null
      }
     }
    }
   ],
   "alerts": [
    "call",
    "remake"
   ]
  }
 ]
};
