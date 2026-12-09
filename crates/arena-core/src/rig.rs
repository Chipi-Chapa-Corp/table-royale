use serde::{Deserialize, Serialize};

pub const MAX_JOINTS: usize = 4;
pub const ACTION_DIM: usize = MAX_JOINTS + 6;
pub const OBS_DIM: usize = 56;
pub const NUM_FIGHTER_ARCHETYPES: usize = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    Revolute,
    Prismatic,
    Continuous,
    Fixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ColliderShape {
    #[default]
    Box,
    Cylinder,
    Rocker,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartSpec {
    pub id: String,
    pub is_core: bool,
    pub initial_pos: [f32; 3],
    pub half_extents: [f32; 3],
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
    pub joint_hp: f32,
    pub weapon_mult: f32,
    #[serde(default)]
    pub collider_shape: ColliderShape,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointSpec {
    pub name: String,
    pub parent: String,
    pub child: String,
    pub kind: JointKind,
    pub axis: [f32; 3],
    pub parent_anchor: [f32; 3],
    pub child_anchor: [f32; 3],
    pub limits: [f32; 2],
    pub max_force: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub max_speed: f32,
    pub break_hp: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FighterRig {
    pub id: String,
    pub name: String,
    pub archetype: String,
    pub description: String,
    pub accent_color: [f32; 3],
    pub core_hp: f32,
    pub foot_points: Vec<[f32; 3]>,
    pub parts: Vec<PartSpec>,
    pub joints: Vec<JointSpec>,
}

impl FighterRig {
    pub fn core_index(&self) -> usize {
        self.parts
            .iter()
            .position(|p| p.is_core)
            .expect("fighter rig must contain a core part")
    }

    pub fn part_index(&self, id: &str) -> usize {
        self.parts
            .iter()
            .position(|p| p.id == id)
            .expect("joint references unknown part id")
    }

    pub fn morphology_features(&self) -> [f32; 5] {
        let core = &self.parts[self.core_index()];
        let total_mass: f32 = self.parts.iter().map(|p| p.mass).sum();
        let joint_code = match self
            .joints
            .iter()
            .find(|j| j.kind != JointKind::Fixed)
            .map(|j| j.kind)
        {
            None | Some(JointKind::Fixed) => 0.0,
            Some(JointKind::Prismatic) => 0.5,
            Some(JointKind::Revolute) => 1.0,
            Some(JointKind::Continuous) => -1.0,
        };
        [
            (total_mass / 35.0).clamp(0.0, 2.0),
            (core.half_extents[1] / 0.7).clamp(0.0, 2.0),
            (core.half_extents[0] / 0.7).clamp(0.0, 2.0),
            (core.half_extents[2] / 0.7).clamp(0.0, 2.0),
            joint_code,
        ]
    }
}

pub struct BuiltinRoster {
    pub rigs: Vec<FighterRig>,
}

impl BuiltinRoster {
    pub fn all_ids() -> &'static [&'static str] {
        &[
            "wooden_table",
            "monobloc_chair",
            "drawer_cabinet",
            "barber_chair",
            "vintage_cabinet",
            "gothic_cabinet",
            "gothic_commode",
            "office_desk",
            "bar_stool",
            "rocking_chair",
            "velvet_sofa",
            "tufted_ottoman",
            "school_desk",
            "picnic_table",
            "tool_cart",
            "treasure_chest",
            "electric_stove",
            "folding_screen",
            "tool_chest",
            "wheelchair",
            "folding_table",
            "folding_chair",
            "folding_stool",
            "dynasty_cabinet",
            "step_ladder",
        ]
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load() -> Self {
        let jsons = [
            include_str!("../../../assets/fighters/wooden_table/rig.json"),
            include_str!("../../../assets/fighters/monobloc_chair/rig.json"),
            include_str!("../../../assets/fighters/drawer_cabinet/rig.json"),
            include_str!("../../../assets/fighters/barber_chair/rig.json"),
            include_str!("../../../assets/fighters/vintage_cabinet/rig.json"),
            include_str!("../../../assets/fighters/gothic_cabinet/rig.json"),
            include_str!("../../../assets/fighters/gothic_commode/rig.json"),
            include_str!("../../../assets/fighters/office_desk/rig.json"),
            include_str!("../../../assets/fighters/bar_stool/rig.json"),
            include_str!("../../../assets/fighters/rocking_chair/rig.json"),
            include_str!("../../../assets/fighters/velvet_sofa/rig.json"),
            include_str!("../../../assets/fighters/tufted_ottoman/rig.json"),
            include_str!("../../../assets/fighters/school_desk/rig.json"),
            include_str!("../../../assets/fighters/picnic_table/rig.json"),
            include_str!("../../../assets/fighters/tool_cart/rig.json"),
            include_str!("../../../assets/fighters/treasure_chest/rig.json"),
            include_str!("../../../assets/fighters/electric_stove/rig.json"),
            include_str!("../../../assets/fighters/folding_screen/rig.json"),
            include_str!("../../../assets/fighters/tool_chest/rig.json"),
            include_str!("../../../assets/fighters/wheelchair/rig.json"),
            include_str!("../../../assets/fighters/folding_table/rig.json"),
            include_str!("../../../assets/fighters/folding_chair/rig.json"),
            include_str!("../../../assets/fighters/folding_stool/rig.json"),
            include_str!("../../../assets/fighters/dynasty_cabinet/rig.json"),
            include_str!("../../../assets/fighters/step_ladder/rig.json"),
        ];
        let rigs = jsons
            .iter()
            .map(|raw| serde_json::from_str::<FighterRig>(raw).expect("valid embedded rig.json"))
            .collect();
        Self { rigs }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn load() -> Self {
        Self { rigs: Vec::new() }
    }

    pub fn by_id(&self, id: &str) -> &FighterRig {
        self.rigs
            .iter()
            .find(|r| r.id == id)
            .expect("unknown fighter id")
    }

    pub fn index_of(&self, id: &str) -> usize {
        self.rigs
            .iter()
            .position(|r| r.id == id)
            .expect("unknown fighter id")
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn glb_bytes(id: &str) -> &'static [u8] {
        match id {
            "wooden_table" => include_bytes!("../../../assets/fighters/wooden_table/model.glb"),
            "monobloc_chair" => include_bytes!("../../../assets/fighters/monobloc_chair/model.glb"),
            "drawer_cabinet" => include_bytes!("../../../assets/fighters/drawer_cabinet/model.glb"),
            "barber_chair" => include_bytes!("../../../assets/fighters/barber_chair/model.glb"),
            "vintage_cabinet" => {
                include_bytes!("../../../assets/fighters/vintage_cabinet/model.glb")
            }
            "gothic_cabinet" => include_bytes!("../../../assets/fighters/gothic_cabinet/model.glb"),
            "gothic_commode" => include_bytes!("../../../assets/fighters/gothic_commode/model.glb"),
            "office_desk" => include_bytes!("../../../assets/fighters/office_desk/model.glb"),
            "bar_stool" => include_bytes!("../../../assets/fighters/bar_stool/model.glb"),
            "rocking_chair" => include_bytes!("../../../assets/fighters/rocking_chair/model.glb"),
            "velvet_sofa" => include_bytes!("../../../assets/fighters/velvet_sofa/model.glb"),
            "tufted_ottoman" => include_bytes!("../../../assets/fighters/tufted_ottoman/model.glb"),
            "school_desk" => include_bytes!("../../../assets/fighters/school_desk/model.glb"),
            "picnic_table" => include_bytes!("../../../assets/fighters/picnic_table/model.glb"),
            "tool_cart" => include_bytes!("../../../assets/fighters/tool_cart/model.glb"),
            "treasure_chest" => include_bytes!("../../../assets/fighters/treasure_chest/model.glb"),
            "electric_stove" => include_bytes!("../../../assets/fighters/electric_stove/model.glb"),
            "folding_screen" => include_bytes!("../../../assets/fighters/folding_screen/model.glb"),
            "tool_chest" => include_bytes!("../../../assets/fighters/tool_chest/model.glb"),
            "wheelchair" => include_bytes!("../../../assets/fighters/wheelchair/model.glb"),
            "folding_table" => include_bytes!("../../../assets/fighters/folding_table/model.glb"),
            "folding_chair" => include_bytes!("../../../assets/fighters/folding_chair/model.glb"),
            "folding_stool" => include_bytes!("../../../assets/fighters/folding_stool/model.glb"),
            "dynasty_cabinet" => include_bytes!("../../../assets/fighters/dynasty_cabinet/model.glb"),
            "step_ladder" => include_bytes!("../../../assets/fighters/step_ladder/model.glb"),
            _ => panic!("unknown fighter id: {id}"),
        }
    }
}
