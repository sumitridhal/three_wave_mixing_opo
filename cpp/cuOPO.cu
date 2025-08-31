// * Author name: Alfredo Daniel Sanchez
// * email:       alfredo.daniel.sanchez@gmail.com

#include "headers/Libraries.cuh"		// Required libraries
#include "headers/PackageLibraries.cuh"	// Required package libraries

int main(int argc, char *argv[]){
	
	///////////////////////////////////////////////////////////////////////////////////
	// 1. Build the OPO
        is_gpu_available(); 
	// a. set parameters
	real_t lp=0.532, ls=1.064, li=ls*lp/(ls-lp), waist=31.0f, reflectivity = 0.98f;
	real_t Lcr = 5.0e3f, T = 57.0f, Lambda = 7.97f;

	// SESAM parameters
	real_t I_sat = 2.5f; // saturation intensity
	real_t q_ns = 0.01f; // nonsaturable loss
	real_t mod_depth = 0.10f; // modulation depth

	// b. set crystal
	MgOsPPLT * cr1 = new MgOsPPLT(Lcr, T, Lambda, lp, ls, li);
	// cr1->getCrystalProp();


	// c. set cavity
	Cavity<MgOsPPLT> * cav1 = new Cavity<MgOsPPLT>( cr1, 20000.0f, reflectivity );
	//cav1->setEOM( 0.159f*PI, cav1->fsr ); 
    cav1->setGDD( 1.0f );

	real_t alphas = 0.5*( (1-cav1->R)+cr1->alpha_crs*cr1->Lcr ), alphai = alphas; 
	real_t Ith   = EPS0*C*cr1->np*cr1->ns*cr1->ni*cr1->ls*cr1->li*powf((1/cr1->dQ/cr1->Lcr/PI),2)*alphas*alphai/8;
	//real_t N     = atof(argv[1]);
	//printVarOnScreen("N = ", N);
	real_t Power = 6.0f;//N*Ith*(waist*waist*PI); 
	
	// real_t Power = 50.0e-3f;
	printVarOnScreen("Power = ", Power);

   	printVarOnScreen("FSR = ", cav1->fsr);
    printVarOnScreen("trt = ", cav1->trt);

	
	printVarOnScreen("Sat. intensity = ", I_sat);
	printVarOnScreen("q_ns = ", q_ns);
	printVarOnScreen("Modulation depth = ", mod_depth);

    
	cav1->setSatAbs (I_sat, mod_depth, q_ns);

	// d. set electric fields
	EFields<MgOsPPLT> * efs = new EFields<MgOsPPLT>(lp, ls, li, Power, waist, cr1);
	efs->resFields = std::make_tuple(false, true, true); //are (pump,signal,idler) resonant?
	efs->cwField( Power ); efs->noiseGenerator( efs->As ); efs->Ai = efs->As;
	efs->setTimeFreqVectors( cav1->trt );
	// real_t FWHM = 0.2; efs->setTimeFreqVectors( 30*FWHM );	// set time and freq vectors
	// efs->gaussianField( Power, FWHM );	efs->noiseGenerator(efs->As); efs->noiseGenerator(efs->Ai); 

	SaveVectorComplexGPU(efs->As, "input_signal");


	///////////////////////////////////////////////////////////////////////////////////
	// 2. Run the OPO
	Solver<MgOsPPLT> * solv1 = new Solver<MgOsPPLT>(cr1, cav1, efs);
	std::vector<int> save_roundtrips(64); // set of roundtrips to save
	for (uint i = 0; i < save_roundtrips.size(); i++)
		save_roundtrips[i] = NRT - save_roundtrips.size() + i;
	solv1->runOPO(save_roundtrips);
	
	SaveVectorRealGPU(solv1->A->t, "time");
	
	// delete objects
	delete efs, delete cr1, delete cav1;
	return 0;
	
}
