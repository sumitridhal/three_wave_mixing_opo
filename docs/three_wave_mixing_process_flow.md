# Three-Wave Mixing Simulation Process Flow

```mermaid
graph TD
    %% Initialization
    A[Initialize Electric Fields<br/>Ap, As, Ai] --> B[Set Crystal Parameters<br/>dz, Lcr, vp, vs, vi, b2p, b2s, b2i]
    B --> C[Set Cavity Parameters<br/>EOM, GDD, Saturable Absorber]

    %% Main Round Trip Loop
    C --> D[Start Round Trip Loop<br/>r = 0 to NRT-1]

    %% Single Pass Propagation (SSFM)
    D --> E[SSFM: Single Pass Through Crystal]
    E --> F[Initialize z = 0]

    %% RK4 + Dispersion Loop
    F --> G[z < Lcr?]
    G -->|Yes| H[solverRK4: RK4 Integration for dz/2]
    G -->|No| Z[End SSFM]

    %% RK4 Process
    H --> I[Compute k1 = dAdz(A) at z]
    I --> J[Compute k2 = dAdz(A + k1/2) at z + dz/4]
    J --> K[Compute k3 = dAdz(A + k2/2) at z + dz/4]
    K --> L[Compute k4 = dAdz(A + k3) at z + dz/2]
    L --> M[Update A = A + (k1 + 2k2 + 2k3 + k4) * dz/6]

    %% Dispersion Step
    M --> N[dispersion: Apply Linear Effects]
    N --> O[FFT: Time → Frequency Domain]
    O --> P[Apply Linear Operator:<br/>Group Velocity, GVD, Attenuation]
    P --> Q[IFFT: Frequency → Time Domain]

    %% Second RK4 Step
    Q --> R[solverRK4: RK4 Integration for dz/2]
    R --> S[Compute k1 = dAdz(A) at z + dz/2]
    S --> T[Compute k2 = dAdz(A + k1/2) at z + 3dz/4]
    T --> U[Compute k3 = dAdz(A + k2/2) at z + 3dz/4]
    U --> V[Compute k4 = dAdz(A + k3) at z + dz]
    V --> W[Update A = A + (k1 + 2k2 + 2k3 + k4) * dz/6]

    %% Increment z and continue
    W --> X[z = z + dz]
    X --> G

    %% End of Single Pass
    Z --> Y[Apply Cavity Effects]

    %% Cavity Effects
    Y --> AA{EOM Enabled?}
    AA -->|Yes| BB[Apply EOM to As, Ai]
    AA -->|No| CC{GDD Enabled?}
    BB --> CC

    CC -->|Yes| DD[Apply GDD to As, Ai]
    CC -->|No| EE{Saturable Absorber Enabled?}
    DD --> EE

    EE -->|Yes| FF[Apply Saturable Absorber to As, Ai]
    EE -->|No| GG[Apply Boundary Conditions]
    FF --> GG

    %% Boundary Conditions
    GG --> HH{Resonant Fields?}
    HH -->|Yes| II[Apply Reflectivity to As, Ai]
    HH -->|No| JJ[Save Data at Specific Round Trips]
    II --> JJ

    %% Data Saving and Validation
    JJ --> KK{Save at Round Trip r?}
    KK -->|Yes| LL[Save Ap, As, Ai to Files]
    KK -->|No| MM[Check for NaN Values]
    LL --> MM

    %% NaN Check
    MM --> NN{NaN Detected?}
    NN -->|Yes| OO[Simulation Failed<br/>Exit Loop]
    NN -->|No| PP[Compute Continuous Wave Field]

    %% Continue to Next Round Trip
    PP --> QQ{r < NRT-1?}
    QQ -->|Yes| RR[Increment r = r + 1]
    QQ -->|No| SS[End Simulation]
    RR --> D

    %% Final Output
    SS --> TT[Print Timing Information]
    TT --> UU[Simulation Complete]

    %% Styling
    classDef processBox fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef decisionBox fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef loopBox fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef dataBox fill:#e8f5e8,stroke:#1b5e20,stroke-width:2px

    class A,B,C,E,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,BB,DD,FF,II,LL,PP,TT,UU processBox
    class G,AA,CC,EE,HH,KK,NN,QQ decisionBox
    class D,F loopBox
    class OO,SS dataBox
```

## Process Flow Description

### 1. **Initialization Phase**

- Initialize electric field arrays (Ap, As, Ai)
- Set crystal parameters (dispersion, group velocity, attenuation)
- Configure cavity elements (EOM, GDD, saturable absorber)

### 2. **Main Round Trip Loop** (NRT = 10,000 iterations)

- Each round trip represents one complete cavity round trip

### 3. **Single Pass Propagation (SSFM)**

- **Split-Step Fourier Method** through crystal length
- Combines **RK4 integration** with **dispersion effects**

### 4. **RK4 Integration Process**

- **4th-order Runge-Kutta** method for nonlinear coupling
- Computes 4 intermediate steps (k1, k2, k3, k4)
- Updates field arrays with weighted combination

### 5. **Dispersion Application**

- **FFT**: Time domain → Frequency domain
- **Linear Operator**: Group velocity, GVD, attenuation
- **IFFT**: Frequency domain → Time domain

### 6. **Cavity Effects**

- **EOM**: Electro-optic modulation
- **GDD**: Group delay dispersion
- **Saturable Absorber**: Nonlinear absorption

### 7. **Boundary Conditions**

- Apply reflectivity for resonant fields
- Save data at specified round trips

### 8. **Validation & Continuation**

- Check for numerical instabilities (NaN)
- Continue to next round trip or exit on failure

### Key Data Flow:

- **Field Arrays** (Ap, As, Ai) persist across all iterations
- **RK4 Coefficients** (k1-k4) computed for each spatial step
- **Auxiliary Arrays** used for intermediate calculations
- **FFT/IFFT** transforms maintain spectral information
- **Cavity Effects** modify fields between round trips

This creates a continuous evolution simulating light propagation through a nonlinear optical crystal in an optical parametric oscillator cavity.
