# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Describe every item Model 1 knows in terms Model 2 can generalise from:
slot, tier, cost, active, plus 14 yes/no tags (e.g. spirit_resist,
anti_heal) and save them to assets/item_tags.csv.

Tags come from the stats each item shows in its shop tooltip (Deadlock API),
e.g. Toxic Bullets shows HealAmpReceivePenaltyPercent -> anti_heal. A few
effects only appear in the description text (e.g. Dispel Magic's purge);
those are in EXTRA_TAGS / NOT_TAGS. Review the printed list before using it.

Example:
    uv run python src/model2/build_item_tags.py
"""
import polars as pl

from data_retrieval.common import ASSETS_DIR, ROOT_DIR, get_json, write_csv
from data_retrieval.download_assets import ITEMS_URL
from model1.model import load_model

# Tag -> tooltip stats that give it. A stat counts if it is shown and, when
# a minimum is given, its size is at least that (so the small bonus stats
# many items have, like +50 health, don't count).
TAG_STATS = {
    "gun_damage": {"BaseAttackDamagePercent": 8, "BaseAttackDamagePercentAtMaxDuration": 0,
                   "BaseAttackDamagePercentBonus": 0,
                   "HeadShotBonusDamage": 0, "CloseRangeBonusWeaponPower": 0,
                   "LongRangeBonusWeaponPower": 0, "WeaponPowerPerStack": 0,
                   "WeaponDamagePerStack": 0, "CritDamagePercent": 0,
                   "ProcBaseAttackDamagePercent": 0, "AmbushBonusWeaponDamage": 0,
                   "BonusMeleeDamagePercent": 15, "BonusHeavyMeleeDamage": 0},
    "spirit_damage": {"TechPower": 10, "SpiritPower": 10, "BonusSpirit": 0, "ImbuedTechPower": 0,
                      "TechPowerPercent": 0, "Damage": 0, "DPS": 0, "SpiritDamage": 0,
                      "ProcBonusMagicDamage": 0, "DamagePerChain": 0, "TechDamagePercent": 0,
                      "BulletsBonusMagicDamage": 0, "MaxHealthPercentAsDPS": 0,
                      "DotHealthPercent": 0, "DamagePulseAmount": 0, "CurrentHealthDamage": 0,
                      "ExplosionDamage": 0, "MagicIncreasePerStack": 0,
                      "BonusSpiritForChargedAbilities": 0, "AmbushBonusTechPower": 0},
    "fire_rate_ammo": {"BonusFireRate": 9, "BonusClipSizePercent": 20, "BonusClipSize": 0,
                       "AmmoReloadPercent": 0, "ActiveBonusFireRate": 0, "ActivatedFireRate": 0,
                       "FireRateBonus": 0, "FervorFireRate": 0, "FireRatePerKill": 0,
                       "ActiveReloadPercent": 0, "LightMeleeAmmo": 0},
    "bullet_resist": {"BulletResist": 15, "BuffBulletResist": 0, "BulletResistPerStack": 0,
                      "DeflectionPercent": 0},
    "spirit_resist": {"TechResist": 15, "BuffTechResist": 0, "SpiritDamageReductionProc": 0},
    "melee_resist": {"MeleeResistPercent": 0},
    "health_shield": {"BonusHealth": 150, "BonusBaseHealth": 0, "CombatBarrier": 0,
                      "VexBarrierCombatBarrier": 0, "GuardianWardCombatBarrier": 0,
                      "DeathImmunityDuration": 0},
    "healing_lifesteal": {"BulletLifestealPercent": 0, "AbilityLifestealPercentHero": 0,
                          "BonusSpiritLifesteal": 0, "ActiveBonusLifesteal": 0,
                          "Regeneration": 0, "HealingPerCast": 0, "TotalHealthRegen": 0,
                          "HealPercentAmount": 0, "HealOnActivate": 0, "LifestrikeHeal": 0,
                          "LifestealHeal": 0, "HealOnKill": 0, "HealPerStack": 0,
                          "HealFromHero": 0, "HealPercentPerHeadshot": 0,
                          "HealthStealPctHero": 0, "HealOnSuccess": 0, "HealOnVeil": 0,
                          "ParrySuccessHealPercentage": 0, "HealAmpCastPercent": 0,
                          "BonusHealthRegen": 0, "HealLifePercentOutOfCombat": 0},
    "anti_heal": {"HealAmpReceivePenaltyPercent": 0, "HealAmpRegenPenaltyPercent": 0},
    "crowd_control": {"SlowPercent": 0, "MovementSpeedSlow": 0, "MaxSlowPercent": 0,
                      "FreezeDuration": 0, "StatusEffectStun": 0, "StunDuration": 0,
                      "StatusEffectEMP": 0, "StatusEffectDisarmed": 0,
                      "StatusEffectImmobilize": 0},
    "cleanse": {"StatusResistancePercent": 0, "SlowResistancePercent": 0,
                "FervorStatusResistancePercent": 0},
    "resist_shred": {"BulletArmorReduction": 0, "BulletResistReduction": 0,
                     "MagicResistReduction": 0, "TechArmorDamageReduction": 0,
                     "TechArmorGain": 0},
    "mobility": {"BonusMoveSpeed": 1.5, "BonusSprintSpeed": 1.5, "ActiveBonusMoveSpeed": 0,
                 "Stamina": 0, "AirMoveIncreasePercent": 0, "SlideScale": 0, "FlyMoveSpeed": 0},
    # Ability boosts: cooldown, duration, charges, and big range increases
    "cooldown_duration": {"CooldownReduction": 0, "BonusAbilityDurationPercent": 0,
                          "BonusAbilityCharges": 0, "CooldownReductionOnChargedAbilities": 0,
                          "ItemCooldownReduction": 0, "UltimateCooldownReduction": 0,
                          "ImbuedCooldownMultiplier": 0, "CooldownReductionPerHit": 0,
                          "TechRangeMultiplier": 20},
}
TAGS = list(TAG_STATS)

# Effects only in the description text, by item name
EXTRA_TAGS = {
    "Metal Skin": ["bullet_resist"],            # "Become immune to bullets"
    "Dispel Magic": ["cleanse"],                # "Purge all non-ultimate negative effects"
    "Divine Barrier": ["cleanse"],              # "Remove all non-stun debuffs"
    "Indomitable": ["cleanse"],                 # next stun/silence/... is cleansed
    "Cheat Death": ["cleanse"],                 # removes all non-stun debuffs
    "Magic Carpet": ["mobility"],               # flies you away
    "Warp Stone": ["mobility"],                 # teleport
    "Majestic Leap": ["mobility"],              # launch into the air
    "Phantom Strike": ["mobility"],             # teleport to an enemy
    "Refresher": ["cooldown_duration"],         # resets all cooldowns
    "Armor Piercer": ["resist_shred"],          # ignores bullet resist
    "Tankbuster": ["resist_shred"],             # ignores spirit resist
    "Silencer": ["spirit_resist"],              # cuts the target's spirit damage
    "Inhibitor": ["bullet_resist"],             # cuts the target's outgoing damage
}
# Stats that are there but don't mean the tag, by item name
NOT_TAGS = {
    "Cheat Death": ["anti_heal"],               # reduces YOUR healing while death immune
    "Bullet Resist Shredder": ["gun_damage"],   # a spirit item; its weapon damage is minor
}


def number(value):
    """A tooltip value as a number: "1.75m" -> 1.75, None -> 0."""
    try:
        return abs(float(str(value).rstrip("m")))
    except ValueError:
        return 0.0


def shown_stats(item):
    """The stats an item's tooltip shows, as {name: value}."""
    names = []
    for section in item.get("tooltip_sections") or []:
        for attribute in section.get("section_attributes") or []:
            for key in ["properties", "important_properties", "elevated_properties"]:
                names += attribute.get(key) or []
    stats = item.get("properties") or {}
    return {name: (stats.get(name) or {}).get("value") for name in names}


def item_tags(item):
    """The item's 14 tags as {tag: 0 or 1}."""
    stats = shown_stats(item)
    tags = {}
    for tag, minimums in TAG_STATS.items():
        tags[tag] = int(any(name in stats and (minimum == 0 or number(stats[name]) >= minimum)
                            for name, minimum in minimums.items()))
    for tag in EXTRA_TAGS.get(item["name"], []):
        tags[tag] = 1
    for tag in NOT_TAGS.get(item["name"], []):
        tags[tag] = 0
    return tags


def main():
    _, lookups = load_model(ROOT_DIR / "results" / "final" / "model.pt")
    model_items = set(lookups["item_ids"])
    api_items = {item["id"]: item for item in get_json(ITEMS_URL) if item["type"] == "upgrade"}
    items = pl.read_csv(ASSETS_DIR / "items.csv").filter(pl.col("item_id").is_in(model_items))

    rows = [{**{key: row[key] for key in ["item_id", "name", "slot", "tier", "cost", "is_active"]},
             **item_tags(api_items[row["item_id"]])}
            for row in items.iter_rows(named=True)]
    write_csv(ASSETS_DIR / "item_tags.csv", rows)
    print(f"Saved {len(rows)} items to {ASSETS_DIR / 'item_tags.csv'}\n")

    for tag in TAGS:
        names = [row["name"] for row in rows if row[tag]]
        print(f"{tag} ({len(names)}): {', '.join(names)}\n")
    untagged = [row["name"] for row in rows if not any(row[tag] for tag in TAGS)]
    print(f"No tags ({len(untagged)}): {', '.join(untagged)}")


if __name__ == "__main__":
    main()
