"""
Control module for the UUV mission.
Implements a PD (Proportional-Derivative) controller.
"""

class PDController:
    def __init__(self, kp: float = 0.15, kd: float = 0.6):
        """
        Initialize PD controller with given gains.
        
        Args:
            kp (float): Proportional gain. Default 0.15
            kd (float): Derivative gain. Default 0.6
        """
        self.kp = kp
        self.kd = kd
        self.previous_error = None
    
    def act(self, observation: float, reference: float, t: int) -> float:
        """
        Calculate control action using PD control law:
        u[t] = KP·e[t] + KD·(e[t] - e[t-1])
        
        Args:
            observation (float): Current depth y[t]
            reference (float): Desired depth r[t]
            t (int): Current timestep
            
        Returns:
            float: Control action u[t]
        """
        # Calculate current error
        error = reference - observation
        
        # For first timestep, use current error as previous error
        if self.previous_error is None:
            self.previous_error = error
        
        # Calculate control action
        u = self.kp * error + self.kd * (error - self.previous_error)
        
        # Update previous error for next timestep
        self.previous_error = error
        
        return u
    
    def reset(self):
        """Reset controller state."""
        self.previous_error = None