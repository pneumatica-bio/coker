use super::*;

impl ArchivedBytecodeModule {
    /// Iterates archived executables with their index-derived ids.
    pub fn executables(&self) -> impl Iterator<Item = ArchivedExecutableRef<'_>> {
        self.executables
            .iter()
            .enumerate()
            .map(|(function_id, executable)| match executable {
                ArchivedExecutable::Program(program) => {
                    ArchivedExecutableRef::Program(function_id as u16, program)
                }
            })
    }

    /// Iterates archived ordinary programs with their index-derived ids.
    pub fn programs(&self) -> impl Iterator<Item = (u16, &ArchivedProgram)> {
        self.executables
            .iter()
            .enumerate()
            .map(|(function_id, executable)| match executable {
                ArchivedExecutable::Program(program) => (function_id as u16, program),
            })
    }

    /// Returns the archived ordinary program for `function_id`, if present.
    pub fn program(&self, function_id: u16) -> Option<&ArchivedProgram> {
        match self.executables.get(function_id as usize)? {
            ArchivedExecutable::Program(program) => Some(program),
        }
    }

    /// Returns either archived executable kind for `function_id`.
    pub fn executable(&self, function_id: u16) -> Option<ArchivedExecutableRef<'_>> {
        match self.executables.get(function_id as usize)? {
            ArchivedExecutable::Program(program) => {
                Some(ArchivedExecutableRef::Program(function_id, program))
            }
        }
    }

    /// Returns the archived conventional entry program (`function_id == 0`), if present.
    pub fn entry_program(&self) -> Option<&ArchivedProgram> {
        self.program(0)
    }

    /// Validates archived module-level structural and cross-reference invariants.
    pub fn validate_semantics(&self) -> Result<(), BytecodeError> {
        validate_archived_bytecode_module_semantics(self)
    }
}

impl ArchivedExecutableRef<'_> {
    /// Returns the index-derived id of the referenced archived executable.
    pub fn function_id(&self) -> u16 {
        match self {
            Self::Program(function_id, _) => *function_id,
        }
    }
}
