import numpy as np
import random
import math
import scipy
import scipy.constants
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

class Particle():
    def __init__(self,x,y,z,size,sys_size):
        self.position = np.array([x,y,z])
        self.size = size
        self.history = [self.position]
        self.sys_size = sys_size
        self.periodic_coords = []
        for v in self.surr_box_vectors():
            self.periodic_coords.append(self.position + v)
        
    def surr_box_vectors(self):
        #only neighbouring boxes are taken into account as potential energy of lennard jones at larger distances is close to zero
        out = []
        for i in [0,1,-1]:
            for j in [0,1,-1]:
                for k in [0,1,-1]:
                    out.append(np.array([i*self.sys_size,j*self.sys_size,k*self.sys_size]))
        return out
    def get_position(self):
        return self.position
    def write_new_geom(self, new_pos):
        """new_pos = numpy array"""
        self.position = new_pos
        self.history.append(self.position)
        self.periodic_coords = []
        for v in self.surr_box_vectors():
            self.periodic_coords.append(new_pos + v)
    def write_old_geom(self):
        self.history.append(self.position)



class Simulator():
    def __init__(self):
        self.particle_list = []
        self.system_size = None
        self.step_size = None
        self.temp = None

    def generate_system_cubic(self, sys_size, n_particles, part_size):
        #generates particles as a cubic system
        a = 1
        while a*a*a - n_particles < 0:
            a +=1
        tilesize = sys_size/(a+1)
        if tilesize <= part_size*2:
            raise Exception("Too many paticles for current system size!")
        x = tilesize
        y = tilesize
        z = tilesize
        for i in range(0,n_particles):
            self.particle_list.append(Particle(x,y,z,part_size,sys_size))
            x += tilesize
            if x >= sys_size:
                x = tilesize
                y += tilesize
            if y >= sys_size:
                x = tilesize
                y = tilesize
                z += tilesize
            if (i+1) % 250 == 0: print(f"initial coordinates for {i+1} particles generated")
    
    def generate_system_random(self, sys_size, n_particles, min_distance, part_size):
        #generates system with random particle placement
        if min_distance < part_size: print("Warning minimal initial distance between particles is smaller than their defined radius")
        # if (np.pi*min_distance**2*n_particles) >= sys_size**3:
        #     raise Exception("Too many paticles for current system size!")
        else:
            for i in range(0,n_particles):
                if i == 0:
                    self.particle_list.append(Particle(random.random()*sys_size,
                                                       random.random()*sys_size,
                                                       random.random()*sys_size,
                                                       part_size,sys_size))
                else:
                    succ = False
                    while succ == False:
                        c = np.array([random.random()*sys_size,random.random()*sys_size,random.random()*sys_size])
                        for part in self.particle_list:
                            r = np.linalg.norm(part.get_position()-c)
                            if r <= min_distance:
                                break
                        succ = True
                    self.particle_list.append(Particle(c[0],c[1],c[2],part_size,sys_size))
                if (i+1) % 250 == 0: print(f"initial coordinates for {i+1} particles generated")


    def get_energy_diff(self, particle_index, new_position):
        """new_pos = numpy array"""
        #only terms containing "moving particle" are counted, the rest is not changing
        sigma = 3.403 #argon, angstroms
        epsilon = 119.7*scipy.constants.k #argon, joules
        #https://www.sciencedirect.com/science/article/pii/S037843712200838X
        U1 = 0
        U2 = 0
        if self.neglect_dist > self.sys_size:
            raise Exception("Neglection distance is too large for current implementation")
        for i, particle1 in enumerate(self.particle_list):
            for coord in particle1.periodic_coords:
                r1  = np.linalg.norm(coord - self.particle_list[particle_index].get_position())
                r2  = np.linalg.norm(coord - new_position)
                if r1 < self.zero_cutoff or r2 < self.zero_cutoff:
                    continue
                if r1 < self.neglect_dist:
                    U1 += 4*epsilon*((sigma/r1)**12-(sigma/r1)**6)
                if r2 < self.neglect_dist:
                    U2 += 4*epsilon*((sigma/r2)**12-(sigma/r2)**6)
                    # #####
                    # if r2 < 3:
                    #     print(f"new geometry id distance {r2}, U2 = {U2}")
                    # #####
        return U2-U1
    

    def get_energy_diff_solid_balls(self, particle_index, new_position):
        if self.neglect_dist > self.sys_size:
            raise Exception("Neglection distance is too large for current implementation")
        for i, particle1 in enumerate(self.particle_list):
            for coord in particle1.periodic_coords:
                r2  = np.linalg.norm(coord - new_position)
                r1  = np.linalg.norm(coord - self.particle_list[particle_index].get_position())
                if r1 < self.zero_cutoff:
                    continue
                if r2 < (particle1.size + self.particle_list[particle_index].size):
                    return 1e30
        return 0
    
    def rand_vector(self):
        #generated vector is normed, r=1
        u = random.random()
        v = random.random()
        thet = 2*math.pi*u
        phi = np.arccos(2*v-1)
        x = np.sin(thet)*np.cos(phi)
        y = np.sin(thet)*np.sin(phi)
        z = np.cos(thet)
        return np.array([x,y,z])
    
    def wall_check(self,coords,coord_index):
        """coords = np.array, coord_index = index of which coordinate should be checked (x, y or z),
        periodic border condition handling"""
        while coords[coord_index] > self.sys_size or coords[coord_index] < 0:
            if coords[coord_index] > self.sys_size:
                coords[coord_index] = coords[coord_index] - self.sys_size
            elif coords[coord_index] < 0:
                coords[coord_index] = coords[coord_index] + self.sys_size
        return coords

    def run(self, n_steps, n_particles, **kwargs):
        """optional arguments:
        sys_size = size of the system box, step_size = size of the displacement, 
        temp = temperature of the system (for Boltzmann probability calculation)"""
        self.sys_size = kwargs.get("sys_size",10)
        self.step_size = kwargs.get("step_size",0.2)
        self.temp = kwargs.get("temp",273.15)
        self.neglect_dist = kwargs.get("neglect_dist",10) #how far does the particle need to be to be neglected in dU calculation (dU --> 0)
        icond = kwargs.get("icond", "random")
        min_dist = kwargs.get("min_dist", 3) #minimal distance of particles during "random" initial generating
        psize = kwargs.get("part_size", 1)
        pot = kwargs.get("e_pot", "LJ")
        self.zero_cutoff = kwargs.get("zero_cutoff", 1e-6)
        #####
        if icond == "cubic":
            self.generate_system_cubic(self.sys_size, n_particles,psize)
        elif icond == "random":
            self.generate_system_random(self.sys_size, n_particles, min_dist, psize)
        total_count = 0
        for i in range(0,n_steps):
            rnd_index = random.randint(0,n_particles-1)
            new_pos = self.particle_list[rnd_index].get_position()+self.rand_vector()*self.step_size
            for k in range(0,3):
                new_pos = self.wall_check(new_pos,k)
            if pot == "LJ":
                dU = self.get_energy_diff(rnd_index,new_pos)
            elif pot == "SB":
                dU = self.get_energy_diff_solid_balls(rnd_index,new_pos)
                if dU == 1e30:  # Explicitly reject overlap moves
                    if (i+1) % 100 == 0: print(f"{i+1} steps calculated")
                    continue
            if dU > 1e6:  # avoid too large dUs
                    if (i+1) % 100 == 0: print(f"{i+1} steps calculated")
                    continue
            if (dU <= 0) or (np.exp(-dU/(scipy.constants.k*self.temp)) >= random.random()):
                total_count += 1
                for j, part in enumerate(self.particle_list):
                    if j == rnd_index:
                        part.write_new_geom(new_pos)
                    else:
                        part.write_old_geom()
            if (i+1) % 100 == 0: print(f"{i+1} steps calculated")
            #accept new geom
        print(f"""---------------------------
--- Simulation finished ---
---------------------------

Number of particles = {n_particles}
Used temperature = {self.temp} K
Acceptance rate = {total_count/n_steps}
""")
    def get_results(self):
        if self.particle_list == []:
            raise Exception("No simulation has been conducted!")
        else:
            return self.particle_list


class Viewer():
    def __init__(self):
        self.particle_list = None
    
    def load_coords(self,coord_index):
        out = []
        for timestep in range(0,len(self.particle_list[0].history)):
            step = []
            for particle in self.particle_list:
                step.append(particle.history[timestep][coord_index])
            out.append(step)    
        return np.array(out)
    
    def update(self,frame):
        self.scat._offsets3d = (self.x[frame], self.y[frame], self.z[frame])
        return self.scat,

    def run(self, data, sys_size, **kwargs):
        """data = list of 'Patricle' objects"""
        save_ani = kwargs.get("save_ani",False)
        ani_name = kwargs.get("ani_name","animation001.gif")
        self.particle_list = data
        self.x = self.load_coords(0)
        self.y = self.load_coords(1)
        self.z = self.load_coords(2)
        fig = plt.figure()
        self.ax = fig.add_subplot(111, projection='3d')
        t = np.arange(len(self.particle_list))
        self.scat = self.ax.scatter(self.x[0], self.y[0], self.z[0], c=t, cmap="magma", marker='o', s = 40)
        self.ax.set_xlim(0, sys_size)
        self.ax.set_ylim(0, sys_size)
        self.ax.set_zlim(0, sys_size) 
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_zticks([])
        ani = animation.FuncAnimation(fig=fig, func=self.update, frames=len(self.x), interval=0.1)
        if save_ani == True:
            ani.save(filename=ani_name, writer="pillow")
        ### background coloring ##########
        plt.gca().set_facecolor('#FEFEEE')
        plt.gcf().set_facecolor('#FEFEEE')
        ##################################
        plt.show()
    
    def frame(self, data, sys_size, frame):
        self.particle_list = data
        self.x = self.load_coords(0)
        self.y = self.load_coords(1)
        self.z = self.load_coords(2)
        if frame > len(self.x):
            raise Exception("Frame index out of range")
        fig = plt.figure()
        self.ax = fig.add_subplot(111, projection='3d')
        t = np.arange(len(self.particle_list))
        self.scat = self.ax.scatter(self.x[frame], self.y[frame], self.z[frame], c=t, cmap="magma", marker='o', s = 40)
        self.ax.set_xlim(0, sys_size)
        self.ax.set_ylim(0, sys_size)
        self.ax.set_zlim(0, sys_size) 
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_zticks([])
        ### background coloring ##########
        plt.gca().set_facecolor('#FEFEEE')
        plt.gcf().set_facecolor('#FEFEEE')
        ##################################
        plt.show()

    def RDF(self,stepsiz,sys_size,data):
        #last geometry is used
        self.particle_list = data
        print("RDF calculation running")
        x = []
        y = []
        num = int(round(sys_size/stepsiz,0))
        for i in range(0,num):
            x.append(i*stepsiz)
        
        rho = len(self.particle_list)/(sys_size**3)
        niid = []
        for xx in x:
            niid.append(rho*(4*np.pi/3*((xx+stepsiz)**3-(xx)**3)))
        Nis = []
        for i,particle in enumerate(self.particle_list):
            rs = []
            for k,other_particle in enumerate(self.particle_list):
                for coord in other_particle.periodic_coords:
                    r = np.linalg.norm(coord - particle.get_position())
                    if r > 1e-6:
                        rs.append(r)
            for j,xx in enumerate(x):
                count = 0
                for rr in rs:
                    if xx <= rr < (xx + stepsiz):
                        count +=1
                if i == 0:
                    Nis.append(count)
                else:
                    Nis[j] += count
            if (i+1) % 100 == 0: print(f"{i+1} particles counted")
        for j,Ni in enumerate(Nis):
            y.append(Ni/len(self.particle_list)/niid[j])
        print("RDF calculation done")
        ###
        plt.figure()
        plt.plot(x, y, color='#9e2f7f')
        plt.gca().set_facecolor('#FEFEEE')
        plt.gcf().set_facecolor('#FEFEEE')
        plt.xlabel('$r\ [\mathrm{\AA}]$',size = 12, color="#000004")
        plt.ylabel('$g(r)$', size = 12, color="#000004")
        plt.title('RDF', size = 14, color="#000004")
        plt.show()
        


sim = Simulator()
sim.run(n_steps=5000,
        n_particles=500,
        step_size=1,
        sys_size=45,
        temp=10,
        icond="random",
        min_dist=3,
        part_size=1.5,
        e_pot="LJ",
        neglect_dist=8)
see = Viewer()
res = sim.get_results()
#see.run(res,sim.sys_size,
#       ani_name="test.gif", save_ani=False)
#see.frame(res,sim.sys_size,-1)
see.RDF(0.4 ,sim.sys_size,res)

